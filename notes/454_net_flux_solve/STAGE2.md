# The net-flux column solve with the filter, face density, step length, cost and test plan (#454 study, part 2, stage 2)

Continues [NOTE.md](NOTE.md) (derivation, proof, stability without the filter). Code read and run at chengcli/snapy `b495250d46ffa780a8ea830daa4243a84991971e`, the head of #454. CPU, FP64, H2/He/H2O gas, 348 K. The joint test with Sihe's closure is in [STAGE3.md](STAGE3.md). Study material, not for merge: the design exists in a private column model, not in snapy. Labels: **[proved]**, **[computed]** (sampled cases), **[read]**, **[hypothesis]**, **[untested]**.

**Candidates**

- **A**, the net-flux solve: one mass transfer per face carries species and energy.
- **B1**, as defined in stage 1: the same idea on today's implicit matrix, with one momentum-row entry changed.
- **B1c**, added here after the rule was saved: B1 with the explicit flux's own face composition and enthalpy. B1 took its species from the WENO flux but its enthalpy from the donor cell, and that mismatch alone costs 34 K at a moving contact (section 4).

## 1. Results

1. **Filter on, at rest, full gravity:** neither A nor B1c grows, at any of the 12 contrast and step combinations. The current scheme grows up to 44 per step. [computed] The model misses one of its accuracy targets at the usual perturbation size; section 2 says what that limits.
2. **Face density:** a consistent face density does *not* bring growth back with A or B1c. With the current scheme it does, strongly (1.45 to 477 per step). **So the new solve has to come before the #494 fix, or with it.** [computed]
3. **Moving contact, no gravity:** at equal step the coupling adds 1.0 to 2.4 K in the current scheme and at most 0.03 K in A and B1c. The explicit error itself (3.51 K) does not depend on the step. [computed]
4. **Two of my stage-1 hypotheses were wrong** (section 5). The growth of option B with gravity comes from the density reference of the balanced reconstruction, not from the weight of the displaced gas.
5. **Recommendation:** A, with B1c as the fallback. It is a close call (section 8). Drop B1 as first defined.

## 2. Filter and second solve

### What the second solve must do

#480 computes `X + V(F(X) - X)`: X the first solve, F the filter, V the solve again. Today V moves its own species with its own donor, so it can create a new opposing pair that the key does not see ([`implicit_hydro.cpp:428-430`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_hydro.cpp#L428-L430)).

For A and B1c I propose the **net** form: add the filter's exchange `F(X) - X` to the right-hand side and repeat the *same* solve. Each face then still has one net transfer, so no opposing pair can arise. It equals #480's formula while no donor changes. The implementation must keep the first solve's right-hand side and replace its transfers instead of adding to them. For A both forms gave the same growth in all 12 cases, to 0.0001 at equal averaging. For B1c I ran #480's form in four cases and none grew. [computed]

### Validation

48 layers of 500 m, 8 periodic columns, filter at configured CFL 1.2, 0.80/0.05, -10 m/s2.

| check | target | result |
|---|---|---|
| V1: my step against snapy's | 1e-6 of the change | 2e-7 to 5e-7 at 1e-4 K: **pass**. 2e-6 to 5e-6 at 1e-3 K and 1e-5 to 5e-5 at 1e-2 K: **missed**. The difference scales with the amplitude |
| V2: growth of the current scheme | 5 % | **pass** at all four steps |
| V3: perturbation 10 times smaller | 1 % | **pass** at 110 and 150 s; **fail** at 200 s (-2 to -4 %) and 250 s (-25 %) |

| step | measured | this analysis, 3 seeds | perturbation 10 times smaller |
|---|---:|---:|---:|
| 110 s | 1.006 | 1.005-1.006 | 1.001-1.002 |
| 150 s | 2.02-2.05 | 2.070-2.088 | 2.059-2.082 |
| 200 s | 1.09-1.12 | 1.096-1.126 | 1.073-1.083 |
| 250 s | 1.61-1.63 | 1.616-1.617 | 1.188-1.213 |

**What V1 limits.** My rule allows a stability claim with the filter only if V1 passes. It passes at 1e-4 K and not at the 1e-3 K used for the main table. I therefore repeated all 12 cases at 1e-4 K, and the claim rests on that repeat. The measurement itself was made at 1e-3 K; I have none at 1e-4 K, where the current scheme grows more slowly at 250 s (last column).

### Growth, filter on, -10 m/s2

Largest long-run growth per step over 12 starts, perturbation 1e-3 K unless stated; in brackets the transient growth. **Bold** is unstable. "M" is marginal by the rule, only because the transient is above 10.

| contact | step | current scheme | A | B1c | A at 1e-4 K | B1c at 1e-4 K |
|---|---:|---:|---:|---:|---:|---:|
| 0.65/0.05 | 110 s | 1.000 | 1.0000 (4.9) | 1.0000 (5.3) | 1.0003 (3.8) | 1.0006 (5.1) |
| 0.65/0.05 | 150 s | 1.000 | 1.0000 (4.9) | 1.0000 (5.3) | 1.0003 (3.0) | 1.0007 (4.8) |
| 0.65/0.05 | 200 s | 1.001 | 1.0009 (5.4) | 1.0000 (5.3) | 1.0002 (2.5) | 1.0003 (4.4) |
| 0.65/0.05 | 250 s | 1.002 | 1.0007 (5.2) | 1.0000 (5.3) | 1.0003 (2.1) | 1.0002 (3.9) |
| 0.80/0.05 | 110 s | 1.006 | 1.0000 (7.7) | 1.0000 (9.8) | 1.0002 (4.5) | 1.0008 (8.7) |
| 0.80/0.05 | 150 s | **2.103** | 1.0007 (8.0) | 1.0000 (9.8) | 1.0001 (3.4) | 1.0004 (8.0) |
| 0.80/0.05 | 200 s | **1.198** | 1.0003 (7.3) | 1.0000 (9.7) | 1.0000 (3.4) | 1.0008 (4.9) |
| 0.80/0.05 | 250 s | **2.283** | 1.0007 (7.6) | 1.0006 (9.0) | 1.0000 (3.4) | 1.0007 (4.6) |
| 0.90/0.05 | 110 s | **2.636** | 1.0005 (10.7) M | 1.0000 (15.0) M | 1.0001 (6.6) | 1.0008 (11.8) M |
| 0.90/0.05 | 150 s | **1.075** | 1.0006 (10.1) M | 1.0006 (14.7) M | 1.0000 (6.5) | 1.0003 (8.2) |
| 0.90/0.05 | 200 s | **3.404** | 1.0007 (9.7) | 1.0003 (12.5) M | 1.0000 (6.5) | 1.0008 (7.5) |
| 0.90/0.05 | 250 s | **44.429** | 1.0008 (7.9) | 1.0004 (10.6) M | 1.0000 (6.4) | 1.0007 (7.1) |

- **At 1e-4 K, where V1 passes: A is stable in all 12 cases, B1c in 11.** At 1e-3 K: A stable in 10, B1c in 8. No case of either grows, at either size.
- Forty nonlinear steps from 5e-5 m/s noise: peak error at most 6.2e-4 K (A) and 7.3e-4 K (B1c), nothing rejected. Current scheme: up to 161 K, with failed runs.
- B1 as first defined is stable in all 12 too, but fails with moving contacts.
- **Tiny gravity** (-1e-6 m/s2, standing in for zero, which the filter refuses): growth at most 1.001 for both, but the transient reaches 15.3 (A) and 26.1 (B1c), so 8 of 12 cases are marginal for each. Peak error at most 1.3e-3 K. Run at 1e-3 K only, where V1 is missed.
- **The transients come from the density reference.** With a consistent face density they fall to 1.0 (A) and 1.2-1.7 (B1c), at 0.80 and 0.90, 110 and 200 s.
- **Filter off**, -10 and 0 m/s2, all 24 cases: A, B1 and B1c are stable, growth 1.0000, transient at most 2.8, 1.0 and 4.7.
- **Strong noise** (1 m/s, 0.80, 110 s, 40 steps, filter off): peak error 0.1-2.3 K (A), 0.3-1.6 K (B1c), 14-49 K (current scheme).
- No proof covers the filter. The proof in NOTE.md section 5 is for A at zero gravity without it.

## 3. Face density at rest

Single column, filter off, 6 seeds each. Growth per step, range over the seeds.

| solve | contact, step | g | as is | density reference off | consistent face density |
|---|---|---:|---:|---:|---:|
| **A, B1 and B1c** | 0.80 and 0.90, 110 and 200 s | -10 | 1.0000 | 1.0000 | 1.0000 |
| **A, B1 and B1c** | same | -1e-6 | 1.0000 (corrected: A and B1c only; B1 0.37-0.45) | below 0.6 | below 0.6 |
| current | 0.80, 110 s | -10 | 1.000 | 1.44 | 1.45 |
| current | 0.80, 200 s | -10 | 1.004-1.339 | 24.3 | 24.5 |
| current | 0.90, 110 s | -10 | 2.41 | 15.7 | 15.8 |
| current | 0.90, 200 s | -10 | 3.40 | 473 | 477 |

- For the current scheme the effect is far larger than the seed spread, which is at most 0.03 except in the as-is case at 0.80, 200 s.
- For A and B1c there is no spread to compare with: every seed gives the same value in every setting.
- "Consistent" means density computed from the face's own pressure, composition and a reconstructed temperature. It is a switch in a private build to test the risk, not a proposed #494 fix.

**Moving contact with gravity** (0.65/0.05, -40 m/s, peak error in K; implicit step 1.25 s, explicit 0.3125 s):

| g = -0.001 m/s2 | current, key on | A | B1c | explicit |
|---|---:|---:|---:|---:|
| as is | 94.3 | 96.0 | 96.2 | 95.9 |
| density reference off | 9.87 | 3.63 | 3.51 | 3.51 |
| consistent face density | 7.22 | 0.20 | 0.13 | below 1e-4 |

The solve does not cure #494 and the #494 fix does not cure the coupling. At -10 m/s2 with a consistent density, A gives 0.22 K and B1c 0.15 K. The consistent density also removes the explicit error here, which may help part 3; its cause at zero gravity is Sihe's question.

## 4. Step length against coupling

0.65/0.05, -40 m/s, g = 0, 25 s, 384 layers of 500 m, closed ends, 1e5 Pa, WENO5 and HLLC, RK3, filter off. Peak |T - 348 K| over the central 32 layers, in K.

| step | explicit | key off | key on | A | B1c | B1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.3125 s | 3.508 | 4.487 | 4.703 | 3.509 | 3.503 | 37.62 |
| 0.625 s | 3.503 | 5.475 | 5.898 | 3.528 | 3.490 | 37.60 |
| 1.25 s | blows up | 8.955 | 9.834 | 3.605 | 3.468 | 37.58 |
| 2.5 s | - | 15.28 | 16.97 | 3.741 | 3.423 | 37.46 |

**Coupling at equal step** (implicit minus explicit):

| step | key off | key on | A | B1c |
|---|---:|---:|---:|---:|
| 0.3125 s | +0.98 | +1.19 | +0.0001 | -0.006 |
| 0.625 s | +1.97 | +2.39 | +0.025 | -0.013 |

**Step part** (each scheme at 1.25 s minus itself at 0.3125 s): key off +4.47, key on +5.13, A +0.10, B1c -0.04.

- **At 1.25 s the two cannot be separated directly:** the explicit scheme fails at 0.78 s, so there is no explicit run to subtract. Only the sum above 3.51 K is known: +5.45 (key off), +6.33 (key on), +0.10 (A), -0.04 (B1c).
- **Inference:** the explicit error is flat from 0.156 to 0.625 s, and A and B1c stay near it at 1.25 s. So nearly all the excess at 1.25 s is the coupling, whose error grows with the step. It is not an error of taking long steps as such.
- At 12.5 s: 52.8 K (key on), 5.8 K (A), 4.1 K (B1c).
- +40 m/s, 1.25 s: explicit 3.29, key off 8.96, key on 8.83, A 3.23, B1c 3.32. At 0.90/0.05, -40 m/s: explicit 9.44, key off 16.2, key on 18.8, A 9.64, B1c 9.46. (Explicit at 0.3125 s.)

**Settings behind my earlier figures.** All three use 20 steps of 1.25 s and the setup above: 9.83 K is the current scheme with the key on; 3.60 K is A with the pressure response to composition; 96.0 K is A at g = -0.001 m/s2.

## 5. Hypotheses from stage 1

| hypothesis | verdict | evidence |
|---|---|---|
| The weight `h g drho` in the momentum row feeds option B's growth | **refuted** | Without it, growth goes 1.574 to 1.548 (0.80) and 2.291 to 2.272 (0.90), 110 s |
| The leftover heat error drives the pressure change's growth | **refuted** | Resetting T after each step makes it *larger* in 4 of 5 cases, for example 4.02 to 5.48 (0.90, 200 s). Only 0.90 at 110 s improves, 1.15 to 1.00 |
| The hard upwind switch sets the step windows | **refuted for the implicit transfer's donor choice** | Blending it over three widths leaves every growing step growing (130-160, 180, 200-250 s); the two wider ones add 170 and 190 s |

- **What does drive the first two:** the density reference of the balanced reconstruction. With it off, or with a consistent face density, option B's growth is 1.0000 (0.80 and 0.90, 110 s) and so is the pressure change's (0.80 and 0.90, 200 s). [computed] Option B still grows at -1e-6 m/s2, where the reference is active but the weight is negligible, and not at exactly zero, where the reference is off.
- **Still unexplained:** why growth is not monotonic in the step. The key's own opposing-pair switch and the explicit flux's upwinding stayed hard in my test. [hypothesis] One of them sets the windows. Test: blend each in turn.

## 6. Cost and interactions

### Cost

One column of 48 layers, FP64, one CPU thread. The current scheme's times come from snapy's own kernels. A is my hand-written version, which matches the model to 4e-13 but leaves out tangential momentum and input checks. The full stage in snapy and CUDA were **not** timed.

| | current | A | B1c |
|---|---|---|---|
| block size | 3x3 | 3x3 | 3x3 |
| elimination, operations per cell and pass (counted) | 277 | 277 | 277 |
| assembly | 15.6 us | 2.75 us per pass | 15.6 us, plus an update per pass [estimate] |
| solve | 6.7 us | 6.7 us per pass | 6.7 us per pass |
| species and energy | 0.75 us | 0.35 us | like A [estimate] |
| **one solve, 2 passes** | **23 us** (1 pass) | **19 us** | **29 us** [estimate] |
| extra memory per cell | - | about 6 values, on about 36 | same |

- **Donor passes:** 2 in 98-99 % of solves with strong noise, 3 in the rest, no cycling. [computed]
- The current partial matrix already factorises again in the second solve ([`implicit_hydro.cpp:240-243`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_hydro.cpp#L240-L243)), so A and B1c lose nothing there. Starting the second solve from the first one's donors may save a pass. [untested]

### Interactions (same for A and B1c unless stated)

| with | effect | status |
|---|---|---|
| #480's second solve | must repeat the solve with the filter's exchange in the right-hand side, and replace the transfers instead of adding them ([`hydro.cpp:567-590`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro.cpp#L567-L590)) | model computed; code read |
| #488's donor clamp | must limit the *final* net transfer (explicit plus implicit), against what the cell held at the start of the stage. Today it limits the implicit part ([`vic_redistribute_impl.h:120-227`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/vic_redistribute_impl.h#L120-L227)). When it acts, pressure no longer matches the transfer | read; **no clamp acted in any run** |
| acoustic filter | no change to the filter itself | computed |
| clouds | same formulas with zero gas constant for condensate | derived; untested |
| sedimenting species | the settling flux is added to the same x1 flux ([`hydro_forward.cpp:793-801`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro_forward.cpp#L793-L801)). Face composition must be taken from the gas flux without it | read; untested |
| open boundaries | today's implicit part closes the column ends whatever the boundary. The new solve would keep the explicit end flux and add nothing | read; untested |
| CUDA | the donor passes can loop inside the per-column kernel, as the donor cap does ([`implicit_dispatch.cu:69-122`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_dispatch.cu#L69-L122)). Assembly now runs per cell and would have to move into that kernel | read; untested |
| graph capture | with the loop inside the kernel, nothing is read back to the host, so the captured graph does not depend on the data. The option must be in the graph key, next to the present ones ([`stage_executor.cpp:806-810`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/mesh/stage_executor.cpp#L806-L810)). Set a pass limit and a meter for reaching it | read; untested |
| full matrix (scheme 9), FP32 solve | not derived; not run | open |

**Files that would change** (none changed here): in `src/implicit/`, `implicit_hydro.cpp`, `implicit_hydro.hpp`, `vic_kernels.h`, `vic_redistribute_impl.h`, `implicit_dispatch.{hpp,cpp,cu}`, and either a new assembly header (A) or `vic_assemble_impl.h` (B1c); `src/hydro/hydro.cpp`; `src/mesh/stage_executor.{cpp,hpp}`, `meshblock.cpp`, `meshblock_eb.cpp`; the Python binding and stub; the pages for the implicit solver, the filter and configuration; tests.

## 7. Test plan

"Main" means today's scheme. The figures are from this study; a snapy build may differ.

| # | test | pass | today | A / B1c |
|---|---|---|---|---|
| T1 | at rest, 0.65, 0.80, 0.90; g = 0 and -10; 110, 150, 200, 250 s; filter off; 40 steps from 5e-5 m/s noise | peak error <= 0.05 K, nothing rejected | **fails** (key off grows 19 to 10724 per step) | 2e-5 / 1.1e-4 K |
| T2 | T1 with the filter, 8 columns, g = -10 | <= 0.05 K | **fails**, key on: up to 161 K | 6.2e-4 / 7.3e-4 K |
| T3 | moving, 0.65 and 0.90, -40 m/s, and 0.65, +40 m/s; g = 0; 1.25 s, 25 s | within 0.3 K of the explicit peak at 0.3125 s | **fails**: +5.4, +6.8, +5.7 K | 0.21 / 0.04 K |
| T4 | as T3, 0.65, -40 m/s, both at 0.3125 s | within 0.05 K | **fails**: +0.98 K | 0.0001 / 0.006 K |
| T5 | conservation of mass, each species, total energy, T1 to T3 | relative drift <= 1e-12 | passes | 3e-15 at rest |
| T6 | at rest, 0.80, 110 s, 1 m/s noise, filter off | peak <= 5 K, nothing rejected | key on: 14-49 K | 2.3 / 1.6 K |
| T7 | one net donor per face; species sum to the mass transfer | no opposing pair; 1e-13 relative | not met | by construction |
| T8 | option off, against the parent commit, CPU and CUDA, filter on and off | bitwise equal | - | untested |
| T9 | CUDA against CPU, one step from T2 and T3 | 1e-11 relative (proposed) | - | untested |
| T10 | graph capture against eager, CUDA, where the donor pattern changes between steps | bitwise equal, no recapture | - | untested |
| T11 | time of the implicit stage, CPU and CUDA | <= 1.5 times today | - | untested in snapy |
| T12 | a case where the donor clamp acts; a trace species near zero | no partial density below -1e-14 of the row maximum; T5 holds | - | untested |
| T13 | with the #494 fix: T1, and T3 at g = -0.001 and -10 | T1 and T3 limits | - | 0.20, 0.22 / 0.13, 0.15 K with the trial density |
| T14 | clouds, sedimentation, open ends, existing implicit, filter and graph suites | existing limits | - | untested |

**Before any PR:** T1 to T8 and T12 in a snapy build on CPU, then T9 to T11 on CUDA, and T14. T13 before the #494 fix is merged. T1 to T4 are the tests that fail today and should pass with the design.

## 8. Recommendation

**A, with B1c as the fallback.**

| | for A | for B1c |
|---|---|---|
| proof | no growth at zero gravity, any step and contrast, small perturbations | none |
| transient with the filter, -10 m/s2 | at most 10.7 | up to 15.0 |
| moving contact | 0.10 K above explicit | 0.04 K below |
| code | new assembly, independent of the Roe matrix | smaller change |
| cost | about today's | about a quarter more [estimate] |

**What would overturn it:** A growing in a snapy build of T1 or T2; A failing with real clamps, clouds or CUDA where B1c does not; a need to support the full matrix that A cannot meet; or a proof for B1c.

**Order:** the new solve first, or together with the #494 fix. The fix alone would make contacts at rest grow much faster in the current scheme.

## 9. Proved, computed, not done

- **Proved:** only what NOTE.md section 5 states, plus that the net second solve cannot create an opposing pair, because each face has one transfer.
- **Computed:** all growth, transient and moving-contact figures, in a column model for A, B1 and B1c, and in snapy for the current scheme.
- **Not done:** any snapy implementation, CUDA, graph capture, clouds, settling, open ends, FP32, the full matrix, timing of a full stage, other temperatures or layer depths, a case where a clamp acts.

**Changes after the rule was saved** (`RULE2.md`, SHA-256 `d8248e902161f5980fb427514ee55d1a31fc6cc1f10f0ac763d393340093963c`): B1c was added. Starts with growth between 1.001 and 1.02 were iterated longer, because the approach to a frozen temperature offset is slow; a 600-step check gives 1.0000. A first run without this called several cases of A marginal at 1.001-1.003. The 1e-4 K repeat covers more cases than planned. Thresholds did not change.

## 10. Commands

Build `b495250d` with `diag.patch` (it keeps the solve's inputs and adds the trial switch `SNAP_DIAG_WB`: 0 as is, 2 density reference off, 4 consistent face density). `PYTHONPATH` names that install and this directory, `TESTS` that commit's tests directory; `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`. The last argument of `filt.py` and `v2.py` is the number of processes. Output lines are in `results2.txt`.

| command | section |
|---|---|
| `python v1.py`; `python v1b.py 1e-4 2` | 2, V1 |
| `python v2.py C:own 1e-3 110,150,200,250 3 6`; the same with `1e-4` | 2, V2 and V3 |
| `python filt.py 0.9,0.8,0.65 -10 110,150,200,250 A:net,B1c:net 1 1e-3 9` (also `C:own`, `A:own`, `B1:net`; `1e-4`; g `-1e-6`; filter `0` with g `0,-10`) | 2 |
| `sh face.sh` prints the commands of section 3; run its output | 3 |
| `python step.py A:1.25 B1c:1.25 on:1.25 off:1.25 expl:0.3125` (form `scheme:step:g:speed`; `YL=0.90`) | 3, 4 |
| `python hyp.py H3 9`; `python hyp1b.py` with `SNAP_DIAG_WB` 0, 2, 4; `python hyp2.py` | 5 |
| `python strong.py A:0.8:-10:110:1:0`; `python conv.py` | 2 |
| `python bench.py`, then compile and run `bench.cpp` with the build's flags; `python ops.py` | 6 |
