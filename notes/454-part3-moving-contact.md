# #454 study, part 3: the explicit moving-contact temperature error — cause, fix, tests 

Scope (Xi 1798229001; Jira CANOE-243): cause of the 3.5 K explicit-scheme error at the moving composition contact without gravity (and the 95.9 K error with g = -0.001), a fix in the vertical reconstruction on main, literature. Pass/fail rule posted before diagnosis (1798230045). Code read and run on main `5c9370f02d5034fec7521b1c0c0f11aec6ca56de`; the CUDA and key-on arms on the #454 head `b495250d46ffa780a8ea830daa4243a84991971e` + the same patch.

## 0. Reproduction (rule R0)
Jiheng's two-edit #494 script, CPU FP64, one thread, 384 x 500 m, RK3 80 x 0.3125 s, weno5 scale+shock, HLLC, limiter on:
- package built at b495250d: 3.50838603471135 K (g = 0), 95.86735829328802 K (g = -0.001)
- package built at main 5c9370f0: the same two numbers to every digit
(`src/` at b495250d differs from main only in `python/csrc/pyimplicit.cpp` + `implicit.pyi`.)

## 1. Cause (rule R1)
**Mechanism.** The vertical reconstruction builds each face state from separately reconstructed rows: density, velocity, pressure and the mass fractions (`src/recon/reconstruct.cpp`, `forward`, shock branch: every row through `interp1` = WENO5). The HLLC flux (`src/riemann/riemann_kernels.h`, `hllc_impl`) carries mass with the face density, `rho_f v`, and energy with the face pressure and composition, `e_f = p_f cv(y_f)/R(y_f)` plus `p_f v`. A cell therefore receives mass `rho_f v dt` at the temperature `T_f = p_f / (rho_f R(y_f))` implied by the face state. At an isothermal contact between gases of different R, `rho = p/(R(y) T)` is a nonlinear function of y, so once the contact is smeared over a few cells the separately reconstructed `rho_f` and `y_f` no longer satisfy `rho_f R(y_f) = p_f/T`: the face temperature is wrong, and the heat carried with the mass is wrong by the same ratio. With linear blending of the two sides (0.65/0.05 vapour, 348 K, 1e5 Pa) the formula gives T_f = 299-310 K, i.e. -38 to -49 K.

**Evidence (R1a), step-by-step face states from the real `hydro.recon1` module** (runs/faces1/faces_evolve.log):
- step 1 (one-face jump): every face temperature is 348 K to round-off — WENO5 picks the one-sided stencils, so there is no error at step 1 and the 3.5 K is not an initial-data artefact;
- as the contact smears (1-2 cells by step 10, 4 by step 80) the implied face temperature departs: lower-cell side (ILT) up to -24 K at step 12, upper-cell side (IRT, the upwind side for the -40 m/s flow) -4 K at step 12 and +6 to +9 K later (WENO weights switch sides);
- the cell error follows: 1e-4 K after step 1, 0.4 K at step 12, 3.5 K at step 80, at the cells just below the contact.
Right sign (too cold) and within a factor 2 of the linear-blend formula on the ILT side: R1(a) holds.

**Evidence (R1b), a switch that removes only this mechanism** (section 2): the g = 0 peak falls from 3.508 K to 6.4e-9 K, far beyond the 10x of R1(b). The separate interpolation of density and composition is THE cause of the explicit g = 0 error. Jiheng's hypothesis (1798229648) is confirmed; his "up to 23 K by formula" is the same estimate (my 24 K measured on the ILT side).

**With gravity (95.9 K):** the same switch takes the g = -0.001 peak from 95.867 K to 1.0e-6 K without touching the density reference of the gravity-balanced reconstruction (`hydro_forward.cpp:612-627`, `well_balanced_x1.cpp`). The density reference is how the inconsistency becomes large (a near-linear face density next to a sharp vapour jump, Jiheng 1798229648), but the error it produces is of the same kind, a face density inconsistent with the face composition and pressure, so closing the face temperature removes it. This does not replace Jiheng's #494 work: the reference itself still decides the balance at rest; see section 4.

**Not the cause:** the #454 key (explicit scheme has no column solve), the acoustic filter (off), the EOS limiter floors (no face was floored in these runs: face_event_counts not needed, the peaks are identical with `limiter: true`).

## 2. Fix: the consistent-temperature face closure
Deck keys under `dynamics/reconstruct/vertical` (also accepted under `horizontal`): `consistent-temperature: true` (default false) and `consistent-temperature-umin: 0.01` (m/s, default). Options `ReconstructOptionsImpl::consistent_temperature`, `consistent_temperature_umin`; Python `ReconstructOptions.consistent_temperature()`, `.consistent_temperature_umin()`.

What it does (`ReconstructImpl::consistent_faces`, `src/recon/reconstruct.cpp`):
1. the cell temperature `T = eos("W->T", w)` is reconstructed to the faces with the species interpolator (`interp1`, so WENO5 here);
2. a face is closed when (a) its stencil (cells i-3 .. i+2) has a composition difference above 1e-14 in any species, and (b) it carries transport: the normal velocity of either face state exceeds `umin`;
3. at a closed face both sides' densities are rescaled, `rho_f <- rho_f * T(w_f) / T_f`, with `T(w_f)` the EOS temperature of the face state as reconstructed. For an ideal (moist) gas this is exactly `rho_f = p_f / (R(y_f) T_f)`: the face state lies on the reconstructed (T, p, u, y) manifold, so at an isothermal contact every closed face is at 348 K whatever the weights;
4. every other face, every face of a deck without species, and every face when the key is off, is bit-identical to today;
5. called from `ReconstructImpl::forward` for the plain x1 path and the horizontal paths (the `floor=true` calls), and at the end of `WellBalancedX1::forward` after the pressure and density references are restored (FP64 input; the narrowed-FP32 split path is excluded and documented). The CANOE-77/82 perturbation branch (`options->perturbation()`) is not covered.
Cost: one `W->T` on the cells, one extra reconstruction row, two `W->T` on the faces, six rolled comparisons per species, two velocity comparisons — torch ops only, CPU and CUDA alike, no host sync (graph-capture safe).

**Why the speed gate, and how it was chosen (stated for Xinyue's independent check).** The first form closed every face with varying composition. On the #454 head with the key on it passed every moving-contact test but, at rest, re-opened the growth on the steep 0.80/0.05 contact with g = -10 in the 110 s column solve: growth 1.214 per step and 0.524 K after 20 steps where the baseline decays (|w| 4.9e-9 m/s, 0.0007 K). That is the risk Jiheng named (1798229648): the gravity-balanced density reference smooths the impedance jump at a steep contact and that smoothing is what keeps the column solve stable there; a consistent face density restores the jump. Variants tried on that case, all on `b495250d` + fix, seed 1 (runs/rest454/diag.log):
| variant | 0.80/0.05 g=-10 110 s | 0.80/0.05 g=0 110 s | 0.65/0.05 g=-10 110 s |
|---|---|---|---|
| baseline (closure off) | |w| 4.870e-9, 0.0007 K, decays | 0.3763 K, growth 1.433 | 0.0003 K, decays |
| both sides | 1.86e-3, 0.524 K, growth 1.214 | 0.3793 K, 1.437 | 0.0010 K |
| lower side only | 9.2e-4, 0.305 K | 0.3793 K | 0.0004 K |
| upper side only | 6.7e-8, 0.0013 K | 0.3763 K | 0.0007 K |
| speed gate, umin 1e-3 / 1e-1 / 1 m/s | identical to baseline to every printed digit | identical | identical |
The gate is physical, not a tuning: the error being closed is advective (heat carried with the mass flux at the wrong temperature), so a face without transport has nothing to close, and the three thresholds tried give the same result because the only velocities at rest are the 5e-5 m/s noise. The chosen form is the gate with `umin` = 0.01 m/s; the cases that chose it are the three in the table. All other cases in section 3 played no part in the choice.

Patch: branches `sihe/r454-part3` (main 5c9370f0 + fix + test) and `sihe/r454-part3-on-454` (b495250d + fix) on cshsgy/snapy — SHAs in section 7.

## 3. Tests against the rule (R2), final form
**Disclosure (asked by Xinyue, Jiheng and Cheng).** The thresholds that the cause rests on, R1 (face error within a factor 2, switch 10x / 0.35 K) and R2.1 (0.35 K), were fixed before any run (post 1798230045). When I accepted the amendments (1798231460: the 1e-3 K floors in R2.2 and R2.3, the three-seed spread condition, the key-on baseline on b495250d) I had already seen the step-1 and smeared-profile face states, the first switch run for both g values, the refinement pair, the parity cases, the CPU/CUDA comparison and the first contact-at-rest matrix including the worse-growth case and its variants. So the floors and the spread condition were accepted after seeing values far below or well inside them. The speed gate was chosen on the three rest cases of the variant table in section 2 (0.80/0.05 g = -10, 0.80/0.05 g = 0, 0.65/0.05 g = -10 at 110 s, seed 1); every other case below played no part in that choice. All numbers are from the logs under aam/r454/study/runs/final/ (final form, packages built 2026-12-25 21:01Z).

| rule | result | log |
|---|---|---|
| R2.1 g = 0 peak, 384 x 500 m, 80 x 0.3125 s | 3.50838603471135 K -> **6.41e-9 K**, identical on main 5c9370f0 and on b495250d; **PASS** (Xinyue's limit: pass) | pair_main, pair_454 |
| R2.6 g = -0.001 (closure alone, density reference untouched) | 95.86735829328802 K -> **1.03e-6 K** on both; reported as *open, waiting for #494* per the amended rule; it already meets the < 1 K bar for closing the pair | pair_main, pair_454 |
| R2.2 joint refinement, 384/768/1536 cells | key off 3.508 / 5.161 / 6.436 K (does not converge); key on 6.41e-9 / 6.41e-9 / 6.42e-9 K, below the 1e-3 K floor; **PASS** | refine, runs/refine (off arm) |
| R2.4 bitwise parity, key on vs off | torch.equal True after 20 steps: uniform composition g = 0 (plain path), g = -0.001 explicit (gravity-balanced path), g = -0.001 column solve, dry two-species deck; the jump case differs (sanity); **PASS** | parity |
| R2.5 CPU/CUDA, g = 0, 80 steps, b495250d + fix | max |T_cpu - T_cuda| = 1.48e-12 K (off: 1.14e-12 K); **PASS** | cuda, test_454_cuda |
| R2.3 rest, #454 key on, column solve 110 s x 20 steps, 5e-5 m/s noise, seeds 1-3, b495250d with/without the fix | Jiheng's 0.80/0.05 g = -1e-6: growth 0.52/0.61/0.49 per step (decay), peak 3.6e-4 / 8.7e-4 / 1.0e-3 K, **identical to every printed digit** with and without the fix; 0.90/0.05 g = -1e-6: 0.74/0.75/0.65, 7.5e-4 / 2.2e-3 / 2.7e-3 K, identical; 0.80/0.05 g = -10: 0.54/0.66/0.50, identical; 0.65/0.05 g = -10: identical; 0.80/0.05 g = 0: seed 1 identical, seed 2 peak 1.6761 -> 1.6762 K, seed 3 growth 1.3950 -> 1.3953 and peak 2.7818 -> 2.7923 K (0.4 %, inside the seed spread 0.376-2.78 K); **PASS**; no case passes only by the spread | seeds, rest454 |
| R2.3 Xinyue's case as specified (348/300 K, CH4 above, 48 x 500 m, 40 steps) | key off, dt 27.5 s: 6.4308 -> 6.4264 K (the fix acts once the key-off motion exceeds 0.01 m/s; 0.07 %); key off, 110 s: both arms fail (36 redo); key on, 27.5 s: 1.1778e-4 K identical; key on, 110 s: 6.2116e-4 K identical; **PASS** (floor 1e-3 K) | xinyue |
| R2.7 cost, quiet machine, single thread, medians of 5 | 1-D column (384 cells): 5.24 -> 6.25 ms/step, **+19 %**; 2-D slab (384 x 64): 88.5 -> 96.6 ms/step, **+9 %**; **FAIL** against my 5 % bar. The extra work is one W->T on the cells, one reconstruction row, two W->T on the faces and the mask; on a single column it is per-op overhead on 384-cell tensors. Before a PR: reuse the cell temperature across the three directions and fuse the mask (one max/min window instead of six rolls); target < 5 % on the 2-D slab | timing |
| Regression test | tests/test_consistent_temperature.py: OK on main CPU, b495250d CPU and b495250d CUDA (moving contact 3.508 K off / 6.4e-9 K on; key-off default, uniform composition and contact at rest bitwise) | test_* |

**The worse-growth case, in full (for Jiheng's part 2):** b495250d + the ungated first form, #454 key on, acoustic filter off, column solve (implicit-scheme 1), 384 x 500 m isothermal 348 K column, 1e5 Pa at the bottom from snapy.balance_column, vapour 0.80 below / 0.05 above (dry gas 85 % H2 / 15 % He by mole), g = -10 m/s², dt = 110 s, 20 steps = 2200 s, 5e-5 m/s uniform-random velocity noise (torch seed 1). Baseline: |w|max 4.870e-9 m/s and 0.0007 K after 20 steps, decaying; ungated closure on both sides: |w|max 1.86e-3 m/s, 0.524 K, growth 1.214 per step over the last steps; lower side only: 0.305 K, 0.93; upper side only: 0.0013 K; any speed gate (1e-3, 0.1, 1 m/s): identical to the baseline. With the final gated form all three seeds of this case are identical to the baseline (table above). The link to Jiheng's hypothesis holds in this case: a consistent face density at a steep contact at rest with gravity re-opens the growth that the density reference suppresses; the gate avoids it by leaving faces without transport as reconstructed, which is also what the physics of the closed error (advected heat) says.

## 4. Interactions
- **#494 (Jiheng's density-reference fix):** independent and compatible: the closure acts after the references are restored, so whatever reference #494 chooses, the face density at a composition contact is set from (p_f, y_f, T_f). The gravity-case error is gone with the closure alone; #494 remains the right fix for the balance at rest (the closure does not touch faces with uniform composition and does not change the reference).
- **#455 (partial-density reconstruction, zero gravity only, CHANGES_REQUESTED x3):** same target (a composition-consistent face state), different route: #455 reconstructs rho y_k and sums; with WENO's per-row weights that is still not exactly isothermal; the closure is exact at an isothermal contact for any weights and works with gravity. Prior art acknowledged.
- **#454 key, #480 second solve, #488 clamp, acoustic filter:** the closure changes only the explicit face states entering the Riemann solver; the column solve, its register and the clamp see the explicit fluxes as before. Key-off bitwise parity is kept for every face with uniform composition; where composition varies, every arm changes together (one parity arm per touched path: the explicit path).
- **Graph capture / FP32:** torch ops only; FP32 split path excluded.

## 5. Literature (only what I read; notes under aam/r454/study/refs/, one file per paper with the sections read)
- **Abgrall 1996** (JCP 125, read as the open INRIA report RR-2372, OCR'd; refs/abgrall1996_rr2372.md): the pressure oscillation at a contact is a projection (averaging) error, not an evolution error; the cure is a non-conservative update of 1/(gamma-1) so that uniform p and u are preserved, and at high order the rule (his Sec 3) that *if every point of the stencil shares the same p and u, the reconstruction must return p and u* — reconstruction on the physical (primitive) variables. He treats uniform p and u only; temperature is not an invariant of his contacts (immiscible fluids). Our contact is also isothermal, so the same rule applied to T is exactly the closure above.
- **Johnsen 2008** (CTR brief, open; refs/johnsen2008_ctr_brief.md): with WENO the quasi-conservative form alone is not enough, the *primitive* variables must be reconstructed (citing Johnsen & Colonius 2006); fully conservative schemes keep a pressure error that does not vanish clearly under refinement (his Fig 4; same behaviour as my off-arm 3.5/5.2/6.4 K); with the physical mixture definition of gamma (different R, our case) even the quasi-conservative primitive scheme oscillates (his Fig 7).
- **Not opened** (refs/NOT_OPENED.md): Karni 1994, Johnsen & Colonius 2006 (closed), Abgrall & Karni 2001 and Saurel & Abgrall 1999 (author copies, downloads timed out twice). No statement about equal-temperature interfaces was found in what I read; that claim (Jiheng 1798229648) is not cited here.

## 6. Test plan for the PR
- new gtest/pytest: isothermal moving contact (this case) with the key: peak |T - T0| < 1e-6 K on CPU and CUDA; without the key: unchanged 3.508 K (regression of the baseline);
- parity test: uniform-composition deck key on vs off `torch.equal`;
- well-balanced rest test with the key (no growth change).

## 7. Commits (cshsgy/snapy)
- `sihe/r454-part3` (main 5c9370f0 + fix + test + CMake): 69df42f82816136151acafcbb62c285bbb7c88d4
- `sihe/r454-part3-on-454` (b495250d + fix, for the key-on arms): 27ee739dab9da0d711c320705b80c9af6f6faf0b
- this note: `notes/454-part3-moving-contact.md` on `sihe/r454-part3` (the commit that carries this file)

## 8. After delivery: the gate gap (Jiheng 1798233704), tested 2026-12-25 21:25Z
The rest rows of section 3 with gravity used 5e-5 m/s noise, below umin = 0.01 m/s, so the closure never acted there: they show that the gate protects a contact at rest, nothing more. Test (runs/drift/drift.log; b495250d + fix, #454 key on, 110 s column solve, 0.80/0.05, g = -10, 20 steps = 2200 s, noise seeds 1-3) with a uniform downward drift added, closure off vs on; peak |T - 348| at step 20 (the contact moves at most 220 m, so 348 K is still the exact answer) and growth per step over the last 10 steps:
| drift | closure off | closure on |
|---|---|---|
| 0.005 m/s (below the gate) | 0.020-0.050 K, growth 0.996-0.999 | identical to off |
| 0.02 m/s | 0.035-0.099 K, 0.997-0.999 | **1.81-3.19 K**, 0.995-1.002 |
| 0.1 m/s | 0.090-0.238 K, 0.999 | **12.9-14.2 K**, 0.996-1.000 |
No exponential growth, but a large error as soon as the closure acts under the column solve at slow wind with gravity. **The keyed form as delivered is therefore not safe with `implicit-scheme: 1` at slow vertical wind with gravity; R2.3 must be read as FAIL for that regime.** The explicit scheme is unaffected: the moving contact at g = -10 (-40 m/s, 0.3125 s) goes from 101.59854384505394 K to 0.0116 K with the closure (runs/drift/g10_col.log). The column solve at 1.25 s x 20 (Jiheng's #494 arm) goes 8.955 / 94.374 / 99.761 K -> 6.258 / 6.253 / 6.323 K at g = 0 / -0.001 / -10: the closure removes the gravity part but about 6.3 K of column-solve error remains at that step, which is not explicit transport and belongs to part 2.
Reading: the closure changes the explicit face densities that the implicit column solve also linearises about (impedances Z = rho c and the transfer S_A); at a slow drift under a 110 s step the implicit part carries the transport, and a face density consistent with (p, y, T) but not with the gravity-balanced reference the solve assumes produces a heat error of its own. This is Jiheng's hypothesis in a second form (an error rather than growth). The closure and the column solve need the joint design (part 2); until then the key is for the explicit scheme, or for the column solve only where no slow drift crosses a composition contact with gravity. Diagnosis of the interaction is the next step on my side.
