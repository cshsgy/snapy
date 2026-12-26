# #454 study, part 2: a column solve that moves species and heat with the net flux

This is the one text for part 2. It replaces the four stage notes as the thing to read; they stay as the record: [NOTE](NOTE.md) (stage 1), [STAGE2](STAGE2.md), [STAGE3](STAGE3.md), [STAGE4](STAGE4.md). Where stages disagree, the later one is used and section 10 says so.

> **Changed on 2026-12-26: A now uses rule K, with a limit on the net flux** (section 2). Rule K changes which face value A uses where the net flux reverses, or where there is almost no explicit flux. **Every A and B1c result below is for the old rule, without the limit, unless it is marked K.** B1c still has the old rule. Sihe has checked the old rule at `a9122e033beabffd78882fa0acf676d84b555027`, and rule K with the one-pass limit at `3ebe3f587d7534c788f71eb0987160950b5fbadb` ([section 12 of Sihe's note](https://github.com/cshsgy/snapy/blob/ff032b299a464e94f4802eb5a52c11fe9c01cc9c/notes/454-part2-check.md), cshsgy/snapy `ff032b299a464e94f4802eb5a52c11fe9c01cc9c`). The second check was by reading, plus two numpy reruns and no column runs. **Later edits to this file are not yet checked.** The run records and scripts for rule K are in [rule_k](rule_k/README.md).

**Read this first**
- **All results for A and B1c come from a private CPU column model.** Neither exists in snapy.
- "Today" is snapy's own column solve at `b495250d46ffa780a8ea830daa4243a84991971e` (head of #454), with the #454 key on unless stated.
- "The closure" is Sihe's `consistent-temperature` at cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b`. The closure results apply to that commit only. A sample carries over to `bede14e9930a65ac6919b5128e00b9555191436a`, see [CARRYOVER-2026-12-25.md](CARRYOVER-2026-12-25.md).
- "Gate" is the closure's speed limit, `consistent-temperature-umin`. "Peak" is the largest |T - 348 K| over all steps, "last" the value at the last step, both in the 32 layers around the contact.
- **Old rule (D):** the new donor cell's value on those faces. **Rule K:** the reconstructed value. In the scripts, `RULE=D` and `RULE=K` (default).
- 0.80/0.05 means water-vapour mass fraction 0.80 below and 0.05 above. Gravity is in m/s2. FP64, H2/He/H2O, 348 K, 500 m layers.
- Labels: **[proved]**, **[computed]** (sampled cases), **[measured]** (snapy itself or a timer), **[read]** (from code), **[hypothesis]**, **[not measured]**.

## 1. Recommendation

1. **Build A, the net-flux solve. Keep B1c as the fallback.** It is a close call.
2. **Put A in together with Sihe's closure, and only with it.** Rule K needs it: without the closure temporary growth reaches 17.2, against 6.57 with the old rule (section 3). This replaces my earlier advice "before it or with it". The closure with today's solve fails (section 6). A without the closure is not good enough in a lasting wind ([STAGE4, section 4](STAGE4.md#4-lasting-wind)).
3. **Use gate 0 with A.** With the closure's default of 0.01 m/s, A and B1c fail some slow-wind cases.
4. **A carries a limit on its net flux** (section 2). Rule K can otherwise take more of a gas than a cell holds.
5. Next step: a snapy build on CPU, tested as in section 8. **Cheng decides.**

**Why A before B1c** (old rule for both)

| | A | B1c |
|---|---|---|
| proof at zero gravity | yes (section 3) | none |
| filter on, -10, 1e-4 K perturbation | stable in 12 of 12 | stable in 11, one marginal |
| moving contact with the closure, peak | 0.19-0.22 K | 0.13-0.15 K |
| drift with the closure, gate 0, peak | at most 0.0031 K | at most 0.014 K |
| code | new assembly | one matrix entry, plus face values and net transfer |
| one solve | 19 us | 29 us [estimate]; today 23 us. First timing, most likely on a busy machine; for quiet timings see section 7 |

**What would overturn it:** A growing in a snapy build of T1 or T2; A failing with real clamps, clouds or CUDA where B1c does not; a need for the full matrix (`implicit-scheme: 9`) that A cannot meet; a proof for B1c.

## 2. The solve

### Equations

One velocity w carries mass, every gas n and the heat (y_n = rho_n/rho, k = R/cv of the mixture):

```
d_t rho_n + d_z(rho_n w)       = 0
d_t (rho w) + d_z(rho w^2 + p) = rho g
d_t E + d_z(rho w H)           = rho w g          H = sum_n y_n cp_n T + w^2/2

dp = k (dE - w dm + w^2/2 drho) + T sum_n (R_n - k cv_n) drho_n
                                  ^ pressure response to composition; missing in the code today
```

One Runge-Kutta stage. L and R are the cells below and above a face, h the implicit step, Z = rho c, `A` the mass the explicit flux moved, `d` the donor cell:

```
face velocity   S  = S_A + dS,  S_A = A/(h rho_d(A)),  dS = (Z_L dv_L + Z_R dv_R + dp_L - dp_R)/(Z_L + Z_R)
face pressure   dP = (Z_R dp_L + Z_L dp_R + Z_L Z_R (dv_L - dv_R))/(Z_L + Z_R)
net transfer    F  = h rho_d S                    donor below if S > 0, above if S < 0
species, heat   F_n = y_n,f F,   G = H_f F

drho_n,i = -(F_n,up - F_n,lo)/dz
dm_i     = M_i - (h/dz)(dP_up - dP_lo) + h g drho_i
dE_i     = -(G_up - G_lo)/dz + g (F_up + F_lo)/2 + W_i[drho]
dv_i     = (dm_i - v_i drho_i)/rho_i
```

`M_i` is the explicit momentum increment, `W` the code's corrected potential-energy work. A mean flow adds `h S_A drho_d` to F and `v_d dF + A dv_d` to the momentum flux. Solve, take the sign of S, and repeat if a donor changed. The full derivation is in [NOTE, section 2](NOTE.md#2-the-proposed-solve).

- **Unknowns:** (drho, dm, dp), so 3x3 blocks for any number of species. [computed: `band.py`]
- **B1c** keeps today's matrix and changes one entry: the face pressure uses the velocity jump, `c rho^ (dm_L/rho_L - dm_R/rho_R)/2`, not the momentum jump. It forms F, F_n and G as A did under the old rule; rule K and the limit have not been put into it.
- **The #454 key has nothing left to do** in A or B1c: each face has one transfer, so no opposing pair can arise. [proved]

### Wall rows

- **Reflecting wall:** S = 0, so F = F_n = G = 0. The wall pressure change is `dp - Z dv` at the bottom and `dp + Z dv` at the top.
- **Driver-filled through-flow ends:** the explicit end flux is kept and no implicit transfer is added. The implicit change of H2, He and H2O sums to zero over the column to 4e-16 of what is exchanged. [computed: STAGE4]
- Ends that let sound out are not derived.

### Face values from the closure

1. The closure sets the face density `rho_f = p_f/(R(y_f) T_f)`. The Riemann solver turns the faces into explicit transfers of mass A, species A_n and energy G_A. The closure's formula does not change.
2. **Species, rule K:** `y_n,f` is the reconstructed value on the upwind side of the *net* flux F, on every face, reversed faces included. The two values are the lower and upper states the Riemann solver receives. Where F keeps A's direction this equals `A_n/A` to round-off, except where snapy's explicit species limiter has changed the explicit flux.
3. **Heat, rule K:**
   - where F keeps A's direction, `H_f = G_A/A`, the explicit flux's own heat. With the closure on, that is the heat of the same gas at the reconstructed temperature;
   - where F reverses, or where the explicit flux is almost zero (`|A| <= 1e-10 h (Z_L + Z_R)`), `H_f = sum_n cp_n y_n,f T_f + w_f^2/2` of the same reconstructed state the species come from.

   Where F reverses, the explicit part is re-expressed with the new donor *cell's* density.
4. Z and the donor density in `F = h rho_d S` stay cell values.
5. The gate is 0.

**The old rule** took the new donor *cell's* composition and enthalpy on reversed faces and on faces with almost no explicit flux. `RULE=D` still gives it.

**Keeping the explicit heat on the other faces is a design preference, not a test result.** The alternative, B, takes reconstructed heat on every face. **B is equally stable in every growth set run, and its error is often lower.** The reason for K is that the solve then returns the explicit flux exactly when it adds nothing. What K costs against B, as the last contact temperature error: [computed]

| case, closure on | K | B | K against B |
|---|---:|---:|---|
| moving contact, g = 0 | 0.0969 K | 0.0935 K | 4 % higher |
| moving contact, g = -0.001 | 0.119 K | 0.0918 K | 30 % higher, **0.027 K**, the largest difference |
| moving contact, g = -10 | 0.124 K | 0.0984 K | 26 % higher |
| slow drift, 8 cases, 3 seeds | at most 7.5e-4 K | at most 7.5e-4 K | at most 0.6 % higher |
| at rest with small noise, 24 runs | 1.03e-8 K | 1.03e-8 K | same to 1e-12 K |
| strong noise, +-1 and +-5 m/s, 12 runs | 0.0002-0.017 K | 0.0002-0.0074 K | 0.64 to 2.7 times; higher in 8 runs, by at most 0.010 K |

In strong noise the order follows the seed, and runs in uniform gas, with no contact at all, also separate K and B. So that row is probably sound waves and not a contact error. [hypothesis]

### The limit on the net flux

After the donor sides have settled, for each cell i and gas n:

```
Q     = max(0, u_n + explicit increment without the vertical transfer)      what the cell holds
O     = (max(F_n,up, 0) + max(-F_n,lo, 0))/dz                               what it sends out through both faces
theta = min(1, Q/O)
F_n'  = theta(donor cell) F_n,   withheld  w_n = F_n - F_n'
F'    = F - sum_n w_n
G'    = G - sum_n w_n (cp_n T + w^2/2)(donor)      momentum transfer: less sum_n w_n w(donor)
```

- Both cells at a face use the same limited transfer, so conservation is kept. One pass; the matrix is not solved again.
- **Where the limit acts, some heat can cross a face without its mass.** The transfer carries the face's enthalpy, but the withheld share is taken out with the donor cell's. What is left over is `sum_n w_n [cp_n (T_f - T_d) + (w_f^2 - w_d^2)/2]`, with f the face state and d the donor cell. This is exact on faces that take reconstructed heat. On faces that keep the explicit flux's heat, it holds as far as `G_A/A` is the heat of the reconstructed state. Energy is still conserved, because both cells use the same G'. [read; the identity holds to 6e-16 on random columns]
- **Its size is small: at most 0.0071 K in any cell in one solve, and 0.0012 K summed over a run.** Measured in all 38 recorded runs in which the limit acted, repeated with the same results. The limit acted only over dry gas and at a layer of 1e-8 vapour. Over dry gas the most withheld of one gas, from one cell in one solve, was 3.3e-8 of its density; the heat was at most 3.5e-5 J/m2 per face, or 9.3e-11 K. In the over-pressured layer it was 3.1e-4, with 5.4 J/m2 and 2.6e-4 K (2.8e-4 K over the run). In the same layer under a +-20 m/s wind it was 9.3e-3, in 3 of 300 solves, with 181 J/m2 and the 0.0071 K above. That face keeps the explicit flux's heat, and the expression with the reconstructed T_f would give only 0.3 J/m2 there. On such faces the heat is shared among the gases at one common temperature, which is a choice of the measurement. [computed: `rule_k/leftover.py`, `rule_k/leftover.jsonl`]
- **F must follow the gases.** Keeping F and giving the withheld share to the other gases can empty the cell of those.
- **One pass is enough if the cell is not already short before the vertical transfer.** The outflow is then at most Q, and inflow only adds. If the cell is already short, nothing leaves it, but it stays short unless inflow fills it. This is seen with the filter, down to -1.7e-13 of the density before the transfer; no cell ended short there.
- The limit does nothing against new extrema above zero, and it does not replace snapy's explicit limiter for the horizontal fluxes.

### What holds exactly [proved, for the discrete form with closed ends]

Mass, each species, and energy plus potential energy are conserved. Species transfers sum to the mass transfer. This does not depend on the face value or on the limit. **Without the limit positivity is not guaranteed.** With it no gas is taken below zero, under the condition above.

## 3. Linear stability

**Growth** is the long-run factor per step of a small perturbation of a contact at rest. Unstable means above 1.02. "Transient" is the largest temporary growth; above 10 a case is called marginal.

### Proved

For A at zero gravity, uniform T and p, any composition jump, donor-cell reconstruction and small perturbations, the acoustic energy cannot grow over a full RK3 step, at any step or layer depth. The step factor is `R(z) = (z^3 + 23 z^2 + 66 z + 72)/(6 (z+1)(z+4)(2z+3))` with |R| <= 1 for Re z >= 0 ([NOTE, section 5](NOTE.md#5-what-is-proved-about-the-net-flux-solve)). The proof does not cover gravity, WENO5, the filter or the closure.

**Does it carry over to rule K?**

- **Rule K without the limit: yes, in the proof's own setting.** With donor-cell reconstruction the lower and upper face states *are* the two cells, so K and the old rule take the same value on every face. A 20-step check gives the same mass, energy and gases bit for bit, at 0.65 and 0.90, 110 and 250 s. [computed]
- **The limit: only while it does not act.** For a small enough disturbance theta is 1 in every cell that holds the gas it sends out. **No proof covers a step in which the limit acts.**
- **For A as used, the evidence is the column tests only:** WENO5, gravity, the filter, the closure and an acting limit are all outside the proof.

### Rule K [computed]

Growth with 12 starts per case, 0.65, 0.80 and 0.90 over 0.05, 110 to 250 s, g = -10 unless stated.

| set | cases | old rule: growth (transient) | K: growth (transient) |
|---|---:|---:|---:|
| **closure on**, filter on, 1e-4 K | 12 | 1.0000 (1.04) | **1.0000 (1.04)** |
| **closure on**, filter off, 1e-3 K | 12 | 1.0000 (1.01) | **1.0000 (1.01)** |
| closure off, filter on, 1e-4 K | 12 | 1.0003 (6.57) | 1.0002 (**17.2**), 8 marginal |
| closure off, filter off, 1e-3 K, g = 0 and -10 | 24 | 1.0000 (2.77) | 1.0000 (4.48) |

- **So K is used only with the closure.** Without it the reconstructed face temperature at the contact is wrong by 114 to 202 K, and K uses that heat on reversed faces **and** on faces with almost no explicit flux.
- **Both kinds of face can raise the temporary growth.** At 0.90/0.05, 250 s, one start has no reversed face at all under K. Its transient is still 2.67, against 1.27 with the old rule, and B gives the same 2.67. Until the two runs part, only the heat on near-zero faces differs. **How the largest value, 17.2, divides between the two kinds was not separated.**
- **With the closure on** the same choice changes no transient by more than 0.026 (0.65 and 0.90, 110 and 250 s, filter on), and nothing grows.
- **A large face error can remain with the closure on.** In the starts with a pressure kick, filter off, a reversed face can still differ from its donor cell by 114 to 202 K. This happens in all 12 cases (three contrasts, four steps). Those starts do not grow either. The likely reason is that the closure does not correct a face with exactly zero speed on both sides (section 9). [hypothesis]
- **With the limit:** 60 starts over 0.05 gas are identical, because the limit never acts. 24 starts over dry gas, where it acts, keep growth 1.0000 and transient 1.02.

### Filter off, single column, old rule [computed]

0.65, 0.80 and 0.90 over 0.05; g = 0 and -10; 110, 150, 200 and 250 s: 24 cases each.

| scheme | largest growth | unstable | marginal |
|---|---:|---:|---:|
| today, key off | 10724 | 24 | 0 |
| today, key on | 50.4 | 17 | 7 |
| energy change inside the solve | 2.30 | 8 | 0 |
| pressure change inside the solve | 21.1 | 6 | 18 |
| **A** | 1.0000 | **0** | **0** |
| **B1c** | 1.0000 | **0** | **0** |

Sources: `results.csv` for all but B1c; `results2.txt`, "filter off", for B1c. That block has A too, with the same verdicts.

### Filter on, 8 columns, g = -10, old rule [computed]

Growth, with the transient in brackets. A and B1c at 1e-4 K, today's solve at 1e-3 K.

| contact | step | today, key on | A | B1c |
|---|---:|---:|---:|---:|
| 0.65/0.05 | 110-250 s | 1.000-1.002 | at most 1.0003 (3.8) | at most 1.0007 (5.1) |
| 0.80/0.05 | 110 s | 1.006 | 1.0002 (4.5) | 1.0008 (8.7) |
| 0.80/0.05 | 150 s | **2.103** | 1.0001 (3.4) | 1.0004 (8.0) |
| 0.80/0.05 | 200 s | **1.198** | 1.0000 (3.4) | 1.0008 (4.9) |
| 0.80/0.05 | 250 s | **2.283** | 1.0000 (3.4) | 1.0007 (4.6) |
| 0.90/0.05 | 110 s | **2.636** | 1.0001 (6.6) | 1.0008 (11.8), marginal |
| 0.90/0.05 | 150 s | **1.075** | 1.0000 (6.5) | 1.0003 (8.2) |
| 0.90/0.05 | 200 s | **3.404** | 1.0000 (6.5) | 1.0008 (7.5) |
| 0.90/0.05 | 250 s | **44.4** | 1.0000 (6.4) | 1.0007 (7.1) |

- Today's column is the largest of 12 starts, structured ones included. Random starts give less, for example 1.62 at 0.80/0.05, 250 s (section 4).
- Forty nonlinear steps from 5e-5 m/s noise: peak at most 6.2e-4 K (A) and 7.3e-4 K (B1c); today up to 161 K.
- At -1e-6, standing in for zero gravity: no growth above 1.001, but 8 of 12 cases are marginal for each. Run at 1e-3 K only.

### Where the validation missed its targets

- **V1, model step against snapy, target 1e-6 of the change:** met at 1e-4 K (2e-7 to 5e-7), **missed at 1e-3 K** (2e-6 to 5e-6) and at 1e-2 K (1e-5 to 5e-5). The filter-on claims therefore rest on the 1e-4 K runs. There is no measurement in snapy at 1e-4 K.
- **V3, a 10 times smaller perturbation should change growth by at most 1 %:** met at 110 and 150 s, **missed at 200 s** (-2 to -4 %) **and 250 s** (-25 %).
- **V2, today's growth within 5 % of the measured value:** met at all four steps.
- **The stage-1 single-column analysis failed against filter-on growth:** +24 % at 200 s and +41 % at 250 s. It is used for the filter-off table only. The 8-column analysis replaces it with the filter on.

## 4. Growth in today's solve: the open questions

0.80/0.05 at rest, g = -10, filter on, #454 key in the first solve only or in both. [measured, in snapy] Nine seeds.

| step | first solve only | both solves |
|---|---:|---:|
| **250 s** | **1.61-1.63** | **2.12-2.22** |
| 200 s | 1.086-1.123 | 1.225-1.293 |
| 150 s | 2.02-2.09 | 2.02-2.09 |

- **250 s is the clearest evidence for the first solve only.** The ranges are far apart.
- **200 s also points that way, with more scatter.** One batch, whose start differed by round-off, had a "both" run as low as 1.151. The 25 % rule still holds in that batch: the three-seed means are 1.101 and 1.232, so the growth above 1 is 2.3 times larger with both. Even the lowest "both" run against the highest "first only" run of any seed gives 1.23 times.
- **150 s shows no difference.**
- **Growth is not monotonic in the step.** First solve only:

| step | 110 s | 150 s | 200 s | 250 s |
|---|---:|---:|---:|---:|
| growth | 1.006 | 2.0 | 1.1 | 1.6 |

  **The cause is unknown.** Smoothing the implicit transfer's donor switch leaves the growing steps in place, so that switch is not the cause. The key's own switch and the explicit upwinding were not tested. [hypothesis: one of them sets the windows]
- **The key does not stabilise the contact.** At 150 to 250 s it cuts growth from 1613-4893 per step to about 1.1-2.1.
- **At 0.90/0.05, 110 s, full gravity** growth stays near 2.5 with the filter or without: 2.57-2.61 and 2.50-2.52 (8 columns).
- **Heat with the filter on** (joint-test column, 10 s steps): the largest temperature difference from the filter-off run peaks early at **0.37 K**. The 0.21 K quoted before is the later plateau.
- **First only against both where a clamp acts: not measured.** No clamp acted in any of these runs.

A and B1c do not show this growth in the model, so the question matters only if today's solve stays.

Sources: [supplement](https://github.com/jihenghu/snapy/blob/bd3f3642f9accdcb74ad44bb1086b8acd67d2d95/notes/second_solve_key_150_250/SUPPLEMENT.md) and its `results.csv`; [both-solves note](https://github.com/jihenghu/snapy/blob/505bec34f320ea5054cf157d2916cf268da6cbc1/notes/454-second-solve-key-heat-stability.md); STAGE2, section 5.

## 5. Tiny gravity is not zero gravity

Today's solve, at rest, 110 s, key on, filter off, single column. [measured]

| | 0.80/0.05 | 0.90/0.05 |
|---|---:|---:|
| g = 0 | 1.473 | 5.219 |
| g = -1e-6 | 1.000 | 1.000 |
| g = -1e-6, density reference off | up to 1.50 | 8.50 |

- Any nonzero gravity switches on the balanced vertical reconstruction ([`hydro_forward.cpp:612-627`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro_forward.cpp#L612-L627)). Its density reference is what stops the growth at 110 s.
- It does not stop it at every step: 0.90/0.05 at 200 s and -1e-6 grows 2.01 per step (`results2.txt`, section 3).
- #494 gives the same 1.50 and 8.50 at -0.001 with the density reference off.
- So a run at -1e-6 cannot stand in for one at zero.

**Moving contact**, 0.65/0.05, -40 m/s, 25 s, 1.25 s steps, peak. [measured]

| g | key on | key off | main `5c9370f02d5034fec7521b1c0c0f11aec6ca56de` |
|---|---:|---:|---:|
| 0 | 9.83 K | 8.96 K | 8.955 K |
| -0.001 | 94.3 K | 94.4 K | 94.374 K |
| -0.001, density reference off | 9.87 K | 8.98 K | not run |

The jump to 94 K is on main and is separate from #454; it is [#494](https://github.com/chengcli/snapy/issues/494). That face density and face composition then describe different gases, so that the face *temperature* is wrong, was a **[hypothesis]** when #494 was opened. Stage 3 recorded face temperatures of 186 and 478 K in a slow 0.1 m/s wind, not in this case. For the -40 m/s case it remains a hypothesis.

**This constrains the fix.** The density reference causes the 94 K error, but it also holds the contact at rest. With a consistent face density at -10, today's solve grows 1.45 to 477 per step (0.80 and 0.90, 110 and 200 s, filter off). A and B1c stay at 1.0000. [computed]

## 6. Results with the closure

**These runs use the closure at `27ee739dab9da0d711c320705b80c9af6f6faf0b`.** On 2026-12-25 a sample was repeated at `bede14e9930a65ac6919b5128e00b9555191436a` with the same results for A and B1c ([CARRYOVER-2026-12-25.md](CARRYOVER-2026-12-25.md)). **A and B1c have the old rule except in the first subsection.**

### Rule K and the limit [computed]

| case, closure on, gate 0 | old rule | K, no limit | K with the limit |
|---|---:|---:|---:|
| moving contact, g = -10, peak / last | 0.223 / 0.124 K | 0.223 / 0.124 K | bitwise as without |
| drift, 8 cases of the table below | as below | within 0.2 % (seed 21) | bitwise as without |
| lowest mass fraction, 0.80 over **dry** gas, +-5 m/s noise, 6 runs | -5e-19 | **-3.4e-9** | -6.7e-20 |
| same, nearly empty layer (1e-8 vapour) with 5 % over-pressure, 2 runs | 9.5e-9 | **-6.2e-4** | -6.5e-21 |
| same, 8 columns with the filter, dry gas, 4 runs | not run | **-4.7e-8** | -3.2e-16 |

- Conservation of each gas and of energy: at most 5e-15 relative, with and without the limit.
- **What was chosen after seeing results:** the dry-gas case was added after the first strong-noise runs. The harder case fixed in advance turned out not to be a test, since nothing went short; the over-pressured layer replaced it. The limit and its criteria were not changed.
- **Side iteration:** 1 to 3 passes. A few solves under +-5 m/s noise cycled and stopped with one face unsettled, under the old rule too.
- **Not run:** the limit in the lasting wind.
- **B1c keeps the old rule and must be retested with K.** Its 81 lasting-wind runs at a contact are the exception: no face reversed there.

### Contacts at rest under rule K [computed]

Does the rule for faces with almost no explicit flux matter at rest? 0.80 and 0.90 over 0.05, 110 and 200 s, g = -10, 48 layers, closure on, gate 0, noise of 5e-5 m/s, 40 steps, six seeds: 24 runs for each rule, three solves per step.

| | old rule | species only | B | K | K with the limit |
|---|---:|---:|---:|---:|---:|
| jump face has almost no explicit flux, of 2880 solves | 2568 | 2568 | 2568 | 2568 | 2568 |
| jump face reversed, of 2880 solves | 146 | 146 | 146 | 146 | 146 |
| last contact error, largest | 1.03e-8 K | 1.03e-8 K | 1.03e-8 K | 1.03e-8 K | 1.03e-8 K |
| largest difference from the old rule | - | 1.1e-11 K | 7.4e-13 K | 8.5e-13 K | 8.5e-13 K |

- **The runs do test the branch:** the jump face is in it in 89 % of the solves. **All rules agree on the last contact error to 1.1e-11 K, so no change to the rule follows.**
- "Species only" takes the reconstructed species but keeps the donor cell's heat.
- The limit never acts here.
- Every run also reverses at the jump 3 to 9 times, early on. The differences therefore hold both effects.
- Not run at rest: gate 0.01 or the closure off, more than 40 steps, and a rule that changes the near-zero faces alone.

### Closed column, decaying wind

g = -10, 384 layers, 2200 s. Peak / last in K, largest of three seeds. [today: measured; A, B1c: computed]

**First test, gate 0.01 m/s, seeds 1-3. The failures stand as recorded.** Pass: no worse than the better of today's two, for peak and for last.

| 0.80/0.05 | today, closure off | today, closure on | A, closure on | B1c, closure on |
|---|---:|---:|---:|---:|
| 0.02 m/s, 27.5 s | 0.832 / 0.832 | 0.242 / 0.040 | 0.496 / 0.496 **fail** | 0.561 / 0.561 **fail** |
| 0.02 m/s, 110 s | 1.04 / 0.099 | 3.19 / 3.19 | 0.085 / 0.085 pass | 0.256 / 0.256 **fail** |
| 0.1 m/s, 27.5 s | 4.09 / 4.09 | 1.76 / 1.23 | 0.598 / 0.598 pass | 0.691 / 0.691 pass |
| 0.1 m/s, 110 s | 4.46 / 0.238 | 14.2 / 14.2 | 0.233 / 0.233 pass, narrowly | 0.159 / 0.159 pass |

**Confirmation, gate 0, new seeds 21-23, rule saved first.** Today's columns use gate 0.01.

| contact | wind, step | today, closure off | today, closure on | A, gate 0 | B1c, gate 0 |
|---|---|---:|---:|---:|---:|
| 0.80/0.05 | 0.02 m/s, 27.5 s | 0.829 / 0.829 | 0.202 / 0.0419 | 0.00045 / 0.00008 pass | 0.0014 / 0.00008 pass |
| | 0.02 m/s, 110 s | 1.03 / 0.0917 | 1.92 / 1.91 | 0.00013 / 0.00002 pass | 0.00037 / 0.00002 pass |
| | 0.1 m/s, 27.5 s | 4.09 / 4.09 | 1.76 / 1.22 | 0.0022 / 0.0004 pass | 0.0069 / 0.0004 pass |
| | 0.1 m/s, 110 s | 4.48 / 0.245 | 13.4 / 13.4 | 0.00066 / 0.00011 pass | 0.0018 / 0.00011 pass |
| 0.90/0.05 | 0.02 m/s, 27.5 s | 1.39 / 1.29 | 0.986 / 0.828 | 0.00062 / 0.00016 pass | 0.0029 / 0.00015 pass |
| | 0.02 m/s, 110 s | 149 / 95.7 | 70.7 / 70.7 | 0.00019 / 0.00004 pass | 0.00052 / 0.00004 pass |
| | 0.1 m/s, 27.5 s | 6.48 / 6.20 | 4.45 / 4.22 | 0.0031 / 0.00075 pass | 0.014 / 0.00075 pass |
| | 0.1 m/s, 110 s | 68.7 / 67.2 | 85.8 / 85.8 | 0.00096 / 0.0002 pass | 0.0025 / 0.00019 pass |

- **Name both errors.** Today without the closure ends the 0.80/0.05, 0.1 m/s, 110 s run near 0.24 K, but it was 4.5 K wrong on the way.
- **The layer count matters.** With 48 layers the 0.1 m/s cases give other sizes: at 27.5 s a peak of 0.473 K (off) and 0.444 K (on), against 4.07 and 1.75 K with 384 (seed 1).
- **Why the closure fails with today's solve:** the implicit part moves heat that does not match the gas it moves. Without the closure the explicit flux's own heat error partly cancels this. Taken apart for one case (0.80/0.05, 0.1 m/s, 110 s, seed 1). [computed]

### At rest with noise

0.80 and 0.90 over 0.05, 110 and 200 s, g = -10, 48 layers, six seeds, growth per step.

| | gate 0.01 (no face acts) | gate 0 |
|---|---:|---:|
| A, B1c | 1.0000 | 1.0000 |
| today, 0.80, 110 / 200 s | 0.995-1.011 / 1.10-1.12 | **1.19-1.30 / 24.5** |
| today, 0.90, 110 / 200 s | 2.28 / 3.58-3.60 | **15.9 / 479** |

**Today's solve is not safe with gate 0.**

### Moving contact

0.65/0.05, -40 m/s, 384 layers, 25 s, closure on. Peak / last in K. Explicit step 0.3125 s, the others 1.25 s.

| g | explicit | today, key on | A | B1c |
|---|---:|---:|---:|---:|
| 0 | 5.4e-12 / 5.4e-12 | 7.21 / not recorded | 0.194 / 0.097 | 0.131 / 0.049 |
| -0.001 | 1.0e-6 / 6.6e-7 | 7.22 / 6.57 | 0.200 / 0.119 | 0.128 / 0.058 |
| -10 | 0.0116 / 0.0070 | 7.25 / 6.60 | 0.223 / 0.124 | 0.148 / 0.069 |

A and B1c pass (within 0.3 K of the explicit peak). Gate 0 and 0.01 give the same digits where both were run (g = -0.001 and -10). At g = 0 only 0.01 was run for A and B1c.

**Without the closure, g = 0:** the coupling alone adds 0.98 K (key off) and 1.19 K (key on) at 0.3125 s, and 1.97 and 2.39 K at 0.625 s. A and B1c add at most 0.025 K. At 1.25 s the explicit scheme blows up, so step length and coupling cannot be separated there.

### Explicit scheme with gate 0

Safe in every case run: at rest, closed-column drift (0.80 and 0.90, 0.02 and 0.1 m/s), and the #494 contact at g = 0, -0.001 and -10. At 0.80/0.05 the drift peak falls from 0.665 to 0.0094 K (0.02 m/s) and from 0.140 to 0.047 K (0.1 m/s). Uniform gas is bitwise unchanged.

### Lasting wind

Verdicts only. **Sizes are in [STAGE4, section 4](STAGE4.md#4-lasting-wind)**; readers who still have to fix a tolerance for this case should do that first. 0.80/0.05, g = -10, three seeds. "Pass" is no worse than today's better result.

| wind, step | today | A, gate 0.01 | A, gate 0 | B1c, gate 0.01 | B1c, gate 0 |
|---|---|---|---|---|---|
| 0.1 and 0.02 m/s, 27.5 and 44 s | valid | pass | pass | pass | pass |
| 0.1 and 0.02 m/s, 110 s | **invalid** | undecided | undecided | undecided | undecided |
| 0.005 m/s, 27.5 and 44 s | valid | **invalid** | pass | **fail** | pass |
| 0.005 m/s, 110 s | **invalid** | **invalid** | undecided | undecided | undecided |

- Undecided at 110 s: the runs of A and B1c are valid, but there is no valid run of today's solve to compare with. A at 0.005 m/s behind a gate of 0.01 is invalid because a face or two crosses the gate.
- The comparison with the explicit scheme in this set-up is held back.

## 7. Cost and effects on other work

### Cost of rule K and the limit

Same program and settings, 2026-12-26: 48 layers, FP64, one pinned thread, 20 rounds in rotating order, machine load 4 to 5 on 32 cores. Medians, us. [measured, stand-alone]

| input, closure on | today | A, old rule | A, K with the limit | paired difference [quartiles] |
|---|---:|---:|---:|---:|
| at rest, 0.80/0.05, 2 passes | 15.4 | 14.20 | 14.40 | +0.19 [0.14, 0.25] |
| moving, 0.65/0.05, 1 pass | 15.5 | 7.31 | 7.56 | +0.27 [0.21, 0.30] |
| nearly empty layer, the limit acts, 2 passes | 15.6 | 14.38 | 14.90 | +0.55 [0.50, 0.60] |

- **K with the limit costs 1 to 4 % of one solve of A**, and still less than today's solve. Two copies of the old rule differ by 0.02 in the median, with quartiles from -0.13 to +0.11.
- K alone is slightly cheaper than the old rule (-0.13 to -0.20). The limit costs 0.36, or 0.71 where it acts.
- **Included:** the heat of the reconstructed faces. **Not included:** the closure, and passing the face states to the solve.

### Cost, first timing (old rule)

One column of 48 layers, FP64, one CPU thread. [measured, stand-alone: today's kernels are snapy's own, A is my hand-written version without tangential momentum and input checks]

**Do not compare absolute times between sessions,** so not this table with the one above. Only differences within one session count. This table was timed once, with a load average of 31 to 38 on 32 cores. The busy machine is the most likely cause of its higher times; this is not proven. The same program on a quiet machine gives 15.2 us for today's solve and 13.6 us for A. The B1c estimate has the same basis as this table.

| | today | A | B1c |
|---|---|---|---|
| block | 3x3 | 3x3 | 3x3 |
| assembly | 15.6 us | 2.75 us per pass | 15.6 us, plus an update per pass [estimate] |
| elimination and solve | 6.7 us | 6.7 us per pass | 6.7 us per pass |
| species and energy | 0.75 us | 0.35 us | like A [estimate] |
| **one solve** | **23 us**, 1 pass | **19 us**, 2 passes | **29 us**, 2 passes [estimate] |

- **This timing left out one term.** `bench.cpp` did not add the corrected potential-energy work `W[drho]` to A's energy row, while the model has it. No error or growth figure uses that program. The term costs about 0.05 us, 0.4 % of a two-pass solve. It is in `bench.cpp` now, and the program checks the energy row too.
- **Passes:** 2 in 98-99 % of solves with strong noise, 3 in the rest, no cycling in these runs. [computed]
- **Memory:** about 6 more values per cell, on about 36. [counted]
- **The closure costs extra.** Sihe measured +19 % (one column) and +9 % (384 x 64 slab) per explicit step for the first form, and +7 to +11 % and +12 to +13 % for the later lean form ([part 3 note, R2.7](https://github.com/cshsgy/snapy/blob/3e2919418dc3386d4b3e5ccd39fcd89a1123ff99/notes/454-part3-moving-contact.md)). Both miss Sihe's 5 % bar.
- **Not measured:** a full stage with A, A together with the closure, CUDA.

### Effects

| with | effect of A or B1c | status |
|---|---|---|
| #480, second solve | It must repeat the *same* solve with the filter's exchange added to the right-hand side, and **replace** the first solve's transfers. Today it adds to them ([`hydro.cpp:567-590`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro.cpp#L567-L590)). No new opposing pair can then arise | computed in the model; code read |
| #480, factors | No loss: the partial matrix is already factorised again in the second solve ([`implicit_hydro.cpp:240-243`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_hydro.cpp#L240-L243)) | read |
| #488, donor clamp | It must limit the *final* net transfer. A brings its own limit for this (section 2). Today it limits the implicit part ([`vic_redistribute_impl.h:120-227`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/vic_redistribute_impl.h#L120-L227)). When it acts, pressure no longer matches the transfer | read. The limit was tested in the column model; **#488's own clamp did not act in any run** |
| acoustic filter | The filter does not change | computed, without the closure's own code |
| CUDA | The donor passes can loop inside the per-column kernel, as the donor cap does ([`implicit_dispatch.cu:69-122`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_dispatch.cu#L69-L122)). Assembly would move into that kernel | read; not run |
| CUDA graph capture | With the loop inside the kernel nothing is read back, so the graph does not depend on the data. The option must join the graph key ([`stage_executor.cpp:806-810`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/mesh/stage_executor.cpp#L806-L810)). It needs a pass limit and a meter for reaching it | read; not run |
| sedimentation | Face composition must be taken from the gas flux without the settling flux added at [`hydro_forward.cpp:793-801`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro_forward.cpp#L793-L801) | read; not run |
| clouds | Same formulas with a zero gas constant for condensate | derived; not run |
| full matrix (scheme 9), FP32 solve | Not derived, not run | unknown |

## 8. Test plan for a snapy build

**Rule for the fix tests:** each must fail before the change and pass after it. "Before" is today's solve without the closure, because the closure with it is refused. "After" is A with the closure, gate 0. The model's values are what to expect, not limits. **They come from runs with the old rule.** Section 6 gives what was repeated with K.

### Fix tests (fail before, pass after)

| | test | limit | before | A / B1c in the model |
|---|---|---|---|---|
| T1 | at rest; 0.65, 0.80, 0.90; g = 0 and -10; 110-250 s; filter off; 40 steps from 5e-5 m/s noise | peak <= 0.05 K, nothing rejected | fails, key off and on | 2e-5 / 1.1e-4 K without the closure |
| T2 | T1 at -10 with the filter, 8 columns | same | fails: up to 161 K | 6.2e-4 / 7.3e-4 K without the closure |
| T3 | moving, 0.65/0.05, -40 m/s, 1.25 s, 25 s; g = 0, -0.001, -10 | peak <= 0.3 K | fails: 9.83, 94.3, 99.7 K | 0.19-0.22 / 0.13-0.15 K |
| T4 | closed-column drift, 384 layers, section 6, all 8 cases | peak and last <= 0.1 K | fails: peak 0.83-149 K | at most 0.0031 / 0.014 K |
| T5 | lasting wind, section 6, 27.5 and 44 s, set-up and validity rule of STAGE4 | valid, peak <= 0.1 K | fails | verdicts in section 6 |
| T6 | one net transfer per face; species sum to it | no opposing pair; 1e-13 relative | not met with the filter on | by construction |
| T7 | A with the closure is **accepted** | runs | refused by the guard | - |

### Guard tests

The guard is in `HydroImpl::reset` on Sihe's branch ([`hydro.cpp:49-76`](https://github.com/cshsgy/snapy/blob/bede14e9930a65ac6919b5128e00b9555191436a/src/hydro/hydro.cpp#L49-L76) at `bede14e9930a65ac6919b5128e00b9555191436a`; the file is the same at `3e2919418dc3386d4b3e5ccd39fcd89a1123ff99`). It refuses the closure with each of these:

- `implicit-scheme` other than 0;
- `dynamics/perturbation`;
- `dynamics/perturbation-flux`;
- `dynamics/precision: float32`.

**The first must change to ask which solve is used, not whether there is one.** The other three stay.

- **Does it also rule out gate 0 with today's solve? Yes.** [read] The condition looks only at the closure's switch and the scheme, never at the gate, and it covers the vertical and the horizontal key.
- **With the #454 key:** a private merge refuses the two together, as wanted ([CARRYOVER-2026-12-25.md](CARRYOVER-2026-12-25.md), section 3).

| | test | before | after |
|---|---|---|---|
| G1 | today's solve with the closure, gate 0.01 **and** gate 0, vertical, horizontal, both | refused | **still refused** |
| G2 | A with the closure | refused | accepted (this is T7) |
| G3 | `implicit-scheme: 9` with the closure | refused | still refused |
| G4 | A without the closure (**proposal**) | - | refused, with a message naming the closure |
| G5 | FP32 with the closure | refused | still refused, until FP32 is tested |
| G6 | the closure with `perturbation` or `perturbation-flux` | refused | still refused |

**G4 is a proposal, not a required test.** It is for the team to decide. If it is accepted, it becomes required and its message is fixed. If not, A without the closure must be listed as a known failure: 173-205 K in the lasting wind ([STAGE4, section 4](STAGE4.md#4-lasting-wind)), measured with the old rule. Rule K gives one more reason for it (section 3). The scripts here already refuse K without the closure. It would also stop decks with uniform composition, where the closure changes nothing but costs time. A second open choice: with A, should a gate above 0 be refused, or should the default become 0?

### Tests of the limit

Proposed limits. Each case runs with the limit off and on; "before" is A with rule K and the limit off.

| | test | pass | before, in the model |
|---|---|---|---|
| L1 | 0.80 over dry gas, +-5 m/s noise, 384 layers, 110 and 27.5 s, 2200 s, seeds 1-3 | no gas below -1e-14 of the density after any stage | fails: -3.4e-9 |
| L2 | nearly empty layer with 5 % over-pressure, 110 and 27.5 s, 2200 s | as L1; the limit acts with outflow through both faces | fails: -6.2e-4 |
| L3 | L1 on 8 columns with the filter and the second solve, 40 steps of 110 and 250 s | as L1 | fails: -4.7e-8 |
| L4 | L1 to L3 | mass, each gas and energy conserved to 1e-12 relative | holds |
| L5 | T1 to T5, where nothing runs short | bitwise equal with the limit on and off | - |
| L6 | L1 and L3 | contact error and transient at most 1 % larger than with the limit off | holds |
| L7 | a cell already short before the vertical transfer | nothing leaves it; the case is counted and reported | not guaranteed by the limit |
| L8 | the same cases across a block boundary, and CUDA against CPU | same result as one block; 1e-11 relative | not run |

### Must hold throughout

| | test | limit |
|---|---|---|
| H1 | column conservation of mass, each species and total energy in T1 to T5, closed ends | relative drift <= 1e-12 (model: 3e-15 at rest) |
| H2 | **filter together with the closure's own code**, T2 and T3 on 8 columns | limits of T2 and T3. Growth in the model: section 3, K. T3 on 8 columns: not run |
| H3 | option off, against the parent commit, CPU and CUDA, filter on and off | bitwise equal |
| H4 | CUDA against CPU, one step of T2, T3 and T4 | 1e-11 relative (proposed) |
| H5 | graph capture against eager, where donors change between steps | bitwise equal, no recapture |
| H6 | a trace species near zero | L1 to L4 |
| H7 | time of the implicit stage, CPU and CUDA | <= 1.5 times today |
| H8 | smooth profiles with gate 0: error and order against the closure off | limit to be set with Sihe and Xinyue |
| H9 | clouds, settling, open ends; existing implicit, filter and graph suites | existing limits |

**Order:** T1 to T7, G1 to G6, L1 to L7, H1 to H3 and H6 on CPU before any PR. Then L8. Then H4, H5 and H7 on CUDA, and H8 and H9.

## 9. Limits and what is untested

- **No snapy build of A or B1c.** Every number for them is from the column model.
- **Smooth profiles with gate 0.** The closure affects the density error on smooth profiles (part 3), and gate 0 lets it act on more faces.
- The filter with the closure's own code was run for growth only (section 3). Not run: T3 on 8 columns; a case where #488's clamp acts; clouds and settling; CUDA and graph capture; FP32; the full matrix.
- Upward wind in the drift and lasting-wind cases; ends that let sound out; 0.90/0.05 as a moving contact with the closure.
- Contacts in the lasting wind move at most one layer.
- One temperature, one layer depth, water vapour in H2/He only.
- A face with exactly zero speed on both sides is not corrected, even with gate 0.
- The closure results apply to `27ee739dab9da0d711c320705b80c9af6f6faf0b` only.
- No proof covers gravity, the filter, the closure or a step in which the limit acts.
- **Rule K and the limit:** column tests only. Not tested: clouds, snapy itself, several blocks, scheme 9, CUDA, FP32, and the limit in the lasting wind. The shares of reversed and near-zero faces in the growth without the closure: not separated.
- **B1c with rule K:** not run.

## 10. Corrections and sources

**Corrected while checking the tables**

| where | was | is |
|---|---|---|
| STAGE3, section 4, faces acting per stage at rest, gate 0 | 23 to 44 | 10 to 44 (`results3.txt`) |
| STAGE2, section 3, g = -1e-6, "as is" 1.0000 | A, B1 and B1c | A and B1c; B1 decays, 0.37-0.45 per step |
| STAGE4, section 2, A at 0.80/0.05, 0.1 m/s, 27.5 s, peak | 0.0023 | 0.0022 (rounding) |
| STAGE4, section 2, B1c at 0.90/0.05, 0.02 m/s, 27.5 s, last | 0.00016 | 0.00015 (rounding) |
| STAGE2, section 6, the timing program "matches the model to 4e-13" | read as all rows | mass, momentum, He and H2O only. The energy row was not compared, and it lacked the potential-energy term. With the term all five rows match to 6e-13 |
| section 7, timing program | complete | left out `W[drho]`; added 2026-12-26 |
| section 8, guard | named the column solve and FP32 only | four refusals; G6 added |
| "1.000 at tiny gravity" | no step given in places | 110 s only; 0.90/0.05 at 200 s grows 2.01 |

**Where a later stage replaces an earlier one**

| topic | earlier | used here |
|---|---|---|
| order of A and the closure | before it or with it (stages 2, 3) | with it (stage 4) |
| filter on | single column (stage 1) | 8 columns (stage 2) |
| B1 | option B with one entry changed (stage 1) | B1c (stage 2): B1 gives 37.6 K at a moving contact |
| gravity hypotheses of stage 1 | open | refuted (stage 2) |
| gate 0 | added after the results (stage 3) | confirmed with a rule saved first (stage 4) |
| reversed and near-zero faces | donor cell (all stages) | rule K, 2026-12-26. All stage results keep the old rule |
| limit on the net flux | named as missing | section 2, 2026-12-26 |

**Rules, saved before the runs:** `RULE.md`, `RULE2.md`, `RULE3.md`, `RULE4.md`. B1c was added after `RULE2.md` was saved.

**Data:** `results.csv` (section 3, filter off), `results2.txt` (sections 3, 5, 7 and the coupling figures), `results3.txt` (section 6, first test, rest, moving), `results4.txt` with `G_*.log` and `W_*.log` (section 6, confirmation, explicit, lasting wind). Section 5: [equations part](https://github.com/jihenghu/snapy/blob/b1ed5dbd1e7a465e1e15d34dc3fe1f4731fa7570/notes/454-equations-final.md) and #494. Commands are at the end of each stage note.

**Reproducing old results:** set `RULE=D` for every script that runs A, `netflux.py` included. It gives the files of `a9122e033beabffd78882fa0acf676d84b555027` bit for bit in the runs compared. Rule K needs the build with `diag3.patch`, which keeps the face states, and the closure on.

**Timing:** `python bench.py` (build with `diag3.patch`), then `bench bench_rest.bin K` or `D`.

**Rule K, sections 2, 3 and 6:** [rule_k/README.md](rule_k/README.md) has the scripts, the run lists, the records and one command for each. `python rule_k/tables.py` prints the figures from the records and needs no snapy. `rule_k/LEFT_OUT.txt` lists what was left out.
