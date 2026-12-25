# A column solve that carries species and energy by the net flux: derivation and stability (#454 study, part 2, stage 1)

**Read [PART2.md](PART2.md) first.** It is the one text for part 2: recommendation, solve, stability, results, cost and test plan. This note and the later stages are the record behind it.

Code read and run at chengcli/snapy `b495250d46ffa780a8ea830daa4243a84991971e` (head of #454, unchanged at the end). CPU, FP64, H2/He/H2O gas, 48 layers of 500 m, 348 K. Nothing here is proposed for merge. **Stage 2 is in [STAGE2.md](STAGE2.md)**: filter, face density, step length, cost, test plan and recommendation. **Stage 3 is in [STAGE3.md](STAGE3.md)**: decaying wind and the joint test with Sihe's closure. **Stage 4 is in [STAGE4.md](STAGE4.md)**: gate 0 confirmed, lasting wind. Labels: **[proved]**, **[computed]** (sampled cases), **[read]**, **[hypothesis]**.

**Corrected in stage 2** (marked "stage 2" below; growth tables and the proof are unchanged):

- Section 7: option B's 37.57 K at a moving contact does not come from today's matrix. It comes from taking the enthalpy from the donor cell and the species from the WENO flux. With consistent face values the same matrix gives 3.47 K.
- Section 6: both hypotheses about gravity are refuted. The growth needs the density reference of the balanced reconstruction.
- Sections 1 and 8: the filter and the second solve are now covered by computed cases.

## 1. Results

1. **Option B on today's implicit matrix is unstable with gravity**: 1.49 to 2.32 per step at 0.80/0.05 and 0.90/0.05, at all four steps, with the pressure response to composition or without it. [computed]
2. **One matrix term is responsible.** The Roe-type matrix builds the face pressure from the jump in *momentum*. At a density jump that is not zero for a uniform velocity, and it is not dissipative. [proved] Changing that one entry to the *velocity* jump removes the growth in every case. [computed]
3. **Proposed design, the "net-flux solve"** (section 2): no growth in all 24 cases, with gravity and without. [computed] Without gravity, with donor-cell reconstruction, it cannot grow at any step or contrast. [proved, for small perturbations of a column at rest]
4. **Not covered:** a proof with gravity, CUDA, clouds. The acoustic filter and its second solve are in stage 2. The design exists only in a private column model, not in snapy.

## 2. The proposed solve

### Continuous form

One velocity w carries everything:

```
d_t rho_n + d_z(rho_n w) = 0                    each gas n, y_n = rho_n/rho
d_t (rho w) + d_z(rho w^2 + p) = rho g
d_t E + d_z(rho w H) = rho w g                  H = sum_n y_n cp_n T + w^2/2
p = T sum_n R_n rho_n
```

Pressure for given changes, with k = R/cv of the mixture:

```
dp = k (dE - w dm + w^2/2 drho) + T sum_n (R_n - k cv_n) drho_n
                                  ^ pressure response to composition; missing in the code today
```

### Discrete form, one Runge-Kutta stage

Cell i has rho, v, T, p, y_n at the start of the stage. h is the implicit step, dz the layer depth, Z = rho c the acoustic impedance. L and R are the cells below and above a face. `A` is the mass the explicit flux moved through the face, `d` the donor cell.

```
face velocity     S  = S_A + dS,   S_A = A/(h rho_d(A))
                  dS = (Z_L dv_L + Z_R dv_R + dp_L - dp_R)/(Z_L + Z_R)
face pressure     dP = (Z_R dp_L + Z_L dp_R + Z_L Z_R (dv_L - dv_R))/(Z_L + Z_R)
net transfer      F  = h rho_d S            d = below if S > 0, above if S < 0
species           F_n = y_n,f F
energy            G  = H_f F

drho_n,i = -(F_n,up - F_n,lo)/dz
dm_i     = M_i - (h/dz)(dP_up - dP_lo) + h g drho_i
dE_i     = -(G_up - G_lo)/dz + g (F_up + F_lo)/2 + W_i[drho]
dp_i     = -(C_i,up F_up - C_i,lo F_lo)/dz + k_i g (F_up + F_lo)/2 + k_i W_i[drho] - k_i v_i dm_i + k_i v_i^2/2 drho_i
           C_i,f = k_i H_f + T_i sum_n (R_n - k_i cv_n) y_n,f
dv_i     = (dm_i - v_i drho_i)/rho_i
```

- `M_i` is the explicit momentum increment, gravity included. `W` is the code's corrected-potential-energy work, g sigma^2 times the slope of drho.
- **Mean flow** adds `h S_A drho_d` to F and `v_d dF + A dv_d` to the momentum flux.
- **Face values** y_n,f and H_f are the explicit flux's own ratios (A_n/A, G_A/A) where the net flux keeps A's direction. Where it reverses they are the new donor cell's values. The explicit part is then re-expressed with the new donor's density. Keeping the old mass A there is wrong at leading order; my first version did so, and the check in section 5 found it.
- **Boundary rows:** at a reflecting wall S = 0, so F = F_n = G = 0. The wall pressure change is `dp - Z dv` at the bottom and `dp + Z dv` at the top. Open ends are not derived here.
- **Donor choice:** solve, take the sign of S, and repeat if a sign changed. Two passes sufficed in most runs, three at most, with no cycling.

**Unknowns and structure.** The unknowns are (drho, dm, dp) per cell. The matrix is block tridiagonal with **3x3 blocks for any number of species**, plus the same two wall entries that the code already treats by a rank-2 correction. [computed: `band.py`] Species enter only through the coefficients C, and F_n follows by substitution. So species do not enlarge the block, unlike the `3+ns` in Sihe's price table.

### What holds exactly [proved, for the discrete form]

- **Mass, each species, energy plus potential energy:** every change is a face difference and the walls carry nothing. Computed drift over 40 steps from a 1 K disturbance: at most 2.8e-15.
- **Species sum to the total mass:** the y_n,f sum to 1 on each face, so the F_n sum to F.
- **Opposing pairs:** there is one transfer per face, so none can arise inside this solve.
- **Not guaranteed:** positivity. The donor limit of #488 has to act on F.

### Assumptions

Ideal gases with constant heat capacities, no energy offsets, clouds, reactions, diffusion, settling or embedded boundary. Pressure is linearised about the start of the stage. Impedances and face values are frozen within a stage. Tangential momentum is not treated.

## 3. Rule and validation

`RULE.md` was saved before any computation (SHA-256 `f7dc9ffff740202563e33adaa9f08622faa73ac2a774f4eacaa48548dd26e132`). A contact at rest sits exactly on the upwind switches, so the step has no single amplification matrix. It is linear only on each *branch* (fixed switch signs). I therefore report G, the long-run growth of the linearised step over 20 starts, and use branch matrices to explain it.

**Growth per step, 0.80/0.05, -10 m/s2, key in the first solve**

| step | measured, filter on | full step linearised, filter on | measured, filter off | single column, filter off |
|---|---:|---:|---:|---:|
| 110 s | 1.006 | 1.005 | 1.005-1.007 | 1.000 |
| 150 s | 2.02-2.05 | 2.048 | 2.155-2.157 | 2.072 |
| 200 s | 1.09-1.12 | 1.104 | 1.323-1.332 | 1.368 |
| 250 s | 1.61-1.63 | 1.616 | 2.270-2.272 | 2.284 |

- **Full step (8 columns, filter, second solve):** within 5 % at all four steps. This is a weak test, because it uses the same code. Its content is that the branch derivative reproduces the step to 0.3-0.9 % (median) along the orbit.
- **Single column:** within 5 % of snapy *with the filter off*. Against the filter-on values it fails the rule at 200 s (+24 %) and 250 s (+41 %).
- **Key off:** 1590, 3362 and 4806 at 150, 200 and 250 s, against 1614, 3416 and 4890 measured. Within 2 %.
- **Perturbation 10 times smaller:** agrees within the rule at 110 and 150 s, fails at 200 s (1.37 becomes 1.03) and 250 s (2.28 becomes 1.76). There the growth is a long average over switching branches and depends on the start.

**Consequence:** option B is judged below in the single column only, so **only for the filter off**.

## 4. Stability results

Largest growth per step over all starts. **Bold** is unstable by the rule (above 1.02). "p" is the pressure response to composition.

| contact | g | step | key off | key on | energy change | pressure change | B, today's matrix, p | B, one entry changed, p | net-flux solve, no p | **net-flux solve, p** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.65/0.05 | 0 | 110 s | **19.5** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | 0 | 150 s | **41.0** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | 0 | 200 s | **83.8** | **1.121** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | 0 | 250 s | **148** | **1.631** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | -10 | 110 s | **128** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | -10 | 150 s | **361** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | -10 | 200 s | **904** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.65/0.05 | -10 | 250 s | **1788** | 1.000 | 1.000 | 1.012 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | 0 | 110 s | **80.0** | **1.473** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | 0 | 150 s | **181** | **2.861** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | 0 | 200 s | **394** | **5.966** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | 0 | 250 s | **732** | **11.0** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | -10 | 110 s | **637** | 1.000 | **1.611** | 1.000 | **1.577** | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | -10 | 150 s | **1590** | **2.072** | **1.489** | 1.019 | **1.596** | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | -10 | 200 s | **3362** | **1.368** | **1.504** | **1.507** | **1.551** | 1.000 | 1.000 | 1.000 |
| 0.80/0.05 | -10 | 250 s | **4806** | **2.284** | **1.639** | **2.521** | **1.554** | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | 0 | 110 s | **286** | **5.219** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | 0 | 150 s | **687** | **12.0** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | 0 | 200 s | **1588** | **26.8** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | 0 | 250 s | **3123** | **50.4** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | -10 | 110 s | **1732** | **2.405** | **2.262** | **1.151** | **2.299** | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | -10 | 150 s | **3216** | **1.075** | **2.281** | **1.866** | **2.311** | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | -10 | 200 s | **2547** | **3.404** | **2.293** | **4.018** | **2.318** | 1.000 | 1.000 | 1.000 |
| 0.90/0.05 | -10 | 250 s | **10724** | **44.4** | **2.299** | **21.1** | **2.322** | 1.000 | 1.000 | 1.000 |

- *Energy change* and *pressure change* are the two in-solve changes of the earlier note. At rest, the energy change is the same thing as option B on today's matrix without p.
- **Net-flux solve:** stable by the rule in all 24 cases, with p and without. Transient growth is at most 6.5 (with p) and 7.2 (without). Forty nonlinear steps from noise stay below 2e-4 K. Forty more starts per case, with noise in all variables, gave 1.00000 (0.80 and 0.90, with gravity).
- **One entry changed in today's matrix:** also stable in all 24 cases, with p and without. Transient growth is 1.0.
- *Pressure change* and *key on* are often "marginal" at 1.000: transient growth is 33 to 1300.
- The branch radius of the net-flux solve reaches 1.02 where G is 1.000. Starting from those eigenvectors gives 1.000 too, so they leave their branch. [computed]

**The mode that breaks option B on today's matrix** (0.90/0.05, 110 s): a velocity error in the two light-gas cells just above the contact that changes sign every step. The branch eigenvalue is -2.79.

### The term responsible

At zero velocity the Roe-type matrix ([`vic_assemble_impl.h`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/vic_assemble_impl.h)) gives the face pressure `c (dm_L - dm_R)/2`, with m = rho v. The kinetic energy it removes at a face is proportional to

```
rho_R v_R^2 - (rho_L + rho_R) v_L v_R + rho_L v_L^2,     determinant  -(rho_R - rho_L)^2/4
```

which is negative for some velocities at *any* density jump. [proved] So the matrix can feed energy into the contact. That it does so here is computed:

- I undid five differences between the two matrices one at a time and in all 32 combinations, in three cases. **All 20 unstable combinations contain this term**, and with all five undone the independent older model is reproduced (1.574 against 1.577; 2.288 against 2.299; 2.190 against 2.210).
- Alone it is not enough: it needs other differences with it, in how the face velocity or the face density is averaged.
- In the matrix the change is one entry: `c rho^ (dm_L/rho_L - dm_R/rho_R)/2`, with rho^ = sqrt(rho_L rho_R).

My first explanation, a mismatch between the matrix and the HLLC flux, was wrong: undoing the match kept the solve stable, and changing the explicit solver to Roe or LMARS did not change any verdict on option B or the net-flux solve (tested at 0.80 and 0.90, 110 and 200 s, with gravity).

## 5. What is proved about the net-flux solve

**Claim.** Column at rest, no gravity, uniform T and p, any composition jump, donor-cell reconstruction, small perturbations. Then the acoustic energy `sum [p'^2/(2 gamma p) + rho v'^2/2]` does not grow over one full RK3 step, for any step and layer depth.

1. **The pressure equation does not see the switch.** With uniform T, `rho_d C_i,f = gamma_i p` whichever cell is the donor. So `p_i' = -gamma_i p (S_up - S_lo) h/dz`, with no composition and no upwind switch left. This needs the pressure response to composition.
2. **The face formula removes energy:** `[(p_L-p_R)^2 + Z_L Z_R (v_L-v_R)^2]/(Z_L+Z_R)` per face, never negative. The operator is accretive.
3. **The implicit matrix equals the explicit operator,** so with z = (step) x (operator) the three stages give
   `R(z) = (z^3 + 23 z^2 + 66 z + 72)/(6 (z+1)(z+4)(2z+3))`.
4. **|R| <= 1 for Re z >= 0:** the poles are negative, and on z = iy `|den|^2 - |num|^2 = y^2 (143 y^4 + 2375 y^2 + 6768) >= 0`. By von Neumann's inequality the step does not increase the energy.
5. Only a uniform pressure change is neutral. All other parts decay geometrically, so the transfers sum to a finite value and T' and y' stay bounded.

Checked in the model: norm 1.00000000 (to 3e-9) at 110 and 1000 s, and the step equals R(z) to 3e-8.

**Where the proof stops.** With gravity the weight `g drho` depends on which gas crossed the face, so the switch returns. With WENO5 the explicit operator is not the matrix. Both are covered only by the computed cases. With gravity the code's explicit face flux also differs from the cell-based formula near the contact by up to 27 % of the largest flux (1e-5 without gravity; donor-cell reconstruction). That belongs to the balanced reconstruction, as in #494.

## 6. Open questions

**Why the energy change fails with gravity.** The momentum-jump term. *Evidence:* changing that entry alone takes growth from 1.49-2.30 to 1.000. *A test that could refute it:* the same one-entry change built into snapy still grows. Why gravity is needed to excite it is a [hypothesis]: the weight of the displaced gas feeds the pressure. Test: drop only `h g drho` from the solve's momentum row and its explicit partner. **Stage 2: refuted.** Without that term growth is almost the same; without the density reference it is 1.0000.

**Why the pressure change fails with gravity.** A different reason. *Evidence:* the one-entry change does not cure it (4.0 becomes 4.8 at 0.90/0.05, 200 s), and making the energy flux follow does. It is stable up to -3 m/s2 there and grows at -10. [Hypothesis]: the leftover heat error changes the density, and its weight drives the next transfer. Test: reset T to 348 K after each step while keeping p; if it still grows, this is wrong. **Stage 2: refuted.** It still grows, faster in four of five cases.

**Why growth is not monotonic in the step.** Growth depends on whether a growing mode stays on its own branch. *Evidence* (0.80/0.05, -10 m/s2, key on):

| step | growth, largest of 20 starts | what happens |
|---|---:|---|
| 100-120 s | 1.000 | an eigenvalue of 1.14-1.17 exists, but no start stays on it, including the eigenvector itself at 110 s |
| 130-160 s | 1.64-2.07 | at 150 and 160 s a growing mode lies in its own branch (mismatch 1-2 %) and at 150 s grows steadily |
| 170 s | 1.001 | the growing eigenvectors point into another branch (mismatch 49 % or more) |
| 200, 210, 250 s | 1.37-2.28 | the velocity at the contact reverses every step; factors swing between 0.17 and 16, and the growth is their average |

Starts matter: at 150 s only 8 of 20 grow. *A test that could refute it:* replace the upwind switch by a smooth blend; if the windows stay where they are, this is wrong. **Stage 2:** blending the implicit transfer's donor choice leaves the windows in place, so that switch is not the cause; the others were not tested. I have no formula for the window edges.

## 7. Moving contact, for part 3

Not part of the rule. 384 layers, 20 steps of 1.25 s, peak error in K:

| contact, speed, g | key on | B, today's matrix | net-flux solve |
|---|---:|---:|---:|
| 0.65/0.05, -40 m/s, 0 | 9.83 | 37.57 | **3.60** |
| 0.65/0.05, +40 m/s, 0 | 8.83 | 40.81 | **3.23** |
| 0.90/0.05, -40 m/s, 0 | 18.84 | 67.57 | **9.64** |
| 0.65/0.05, -40 m/s, -0.001 | 94.3 | not run | 96.0 |

What is left is the explicit stage's own error: 3.51 K in the first row (stage 2). [computed] The 37.57 K column has inconsistent face values, see the correction at the top. The #494 error is untouched, as expected.

## 8. Facts for the next job

- **Second solve:** the filter's solve would have to use the net flux already in the register as its A. Derived and run in the model in stage 2.
- **#488:** the donor limit must act on F, before species and energy are formed from it.
- **Cost:** the blocks stay 3x3, but the donor choice needs a second pass, with a new factorisation, unless the first donor is accepted.
- **Graph capture:** the repeat until the donors agree is data dependent. A fixed number of passes would be needed.
- **Test plan:** the one-entry change is the cheapest first test in snapy, together with the energy change.

## 9. Limits and later changes to the rule

- CPU only, one temperature, one layer depth, H2O only, reflecting walls, contacts at rest except section 7.
- Everything about option B comes from the model. One step of its unmodified form matches snapy to 2e-10.
- *Changes after the rule was saved:* composition starts are scaled by the size of the composition change, because the rule's norm does not see composition; runs stop early when the factor is constant to 1e-7; eigenvectors of visited branches were added as starts where random starts gave no growth above 1.02; a decaying state counts as no growth. Thresholds did not change.
- *One averaging error corrected:* a first table included the start-up transient in G. The table here was rerun in full.

## 10. Commands

`PYTHONPATH` names a CPU install of `b495250d`, `TESTS` that commit's tests directory; `OMP_NUM_THREADS=1`.

| command | what |
|---|---|
| `python main.py 0.9 110,250` (also `0.8`, `0.65`; `150,200`), then `python tab.py` on the outputs saved as `M1.log` to `M6.log` | section 4, `results.csv` |
| `python val.py 150` | single column: G, branch radius, smaller perturbation |
| `python lin2d.py b 150 12 500 400 0` | full step, filter on |
| `python cgcx.py x 150 12 300 200 0` | snapy, 8 columns, filter off |
| `python abl.py s 0.9 110`; `v -10`; `b` | 32 combinations; one-entry change; other Riemann solvers |
| `python alg.py`, `alg2.py`, `chk.py`, `oper.py`, `st.py` | algebra; norm, operator and conservation checks |
| `python scan.py 100,110,...`, `cone.py 110,150,...`, `pg.py`, `mode.py`, `srch.py`, `mov.py`, `band.py` | section 6; mode; wider search; section 7; matrix shape |

In `scan.py` the printed "flips" column is not used: composition dominates it. `cone.py` measures the reversal directly. `runs.txt` holds the output lines of the side checks.
