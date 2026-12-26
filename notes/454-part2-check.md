# Independent cross-check of part 2 of the #454 study

Part 2: Jiheng's `PART2.md` at jihenghu/snapy a9122e033beabffd78882fa0acf676d84b555027 (notes/454_net_flux_solve/, with NOTE.md, STAGE2.md, STAGE3.md, STAGE4.md, RULE.md to RULE4.md and the scripts). Checked by Sihe Chen, 2026-12-25 to 2026-12-26. Scope as set by Jiheng (thread 1798238802, accepted 1798238836): confirm the equations, the tables and the test plan, or list what is wrong; no reruns of A or B1c; the closure results apply to cshsgy/snapy 27ee739d as a stated limit. Delivered with it, as asked later in the thread: a story-point price for design A (section 10) and the error measure for the smooth-profile limit (section 11).

## Verdict: AGREE, with five findings

The equations of PART2 §2, the proof and tables of §3, the moving-contact and closure tables of §5 and §6, the cost figures of §7 and the test plan of §8 are consistent with each other, with the stage notes they summarise, with the scripts at a9122e03, and with every number I re-derived or reran. No sign error, missing term or inconsistent table was found in the part that carries the results. Five findings, none of which changes the recommendation:

- F1. "snapy refuses A without the closure" is in the test plan as G4, marked proposal, not as a required test. If the team accepts it, G4 moves to the required set and its message is fixed; if not, the lasting-wind figures for A alone (173-205 K, STAGE4 §4) must be listed as a known failure mode of A alone.
- F2. The guard tests G1-G3/G5 describe the closure's guard at cshsgy/snapy 3e291941. At bede14e9 the guard also refuses dynamics/perturbation, perturbation-flux and float32; G5 holds by construction there. Consistent, dated.
- F3. The limit "closure results apply to 27ee739d only" is stated at the top and in §9 but not restated in §6 or §8; the carry-over to bede14e9 is in CARRYOVER-2026-12-25.md (3a980546). A dated line in §6 would close it.
- F4. The timing program `bench.cpp` (line 54) forms A's energy increment without the corrected-potential-energy slope term W@dρ that the model (`netflux.py` line 49) has. PART2 §7 uses bench.cpp only for the 19 µs timing, and the term is a tridiagonal operator, so the timing effect is within its spread (Jiheng: at most 0.5 %). The error and stability tables come from the model, which has the term. §7 should state the omission (Jiheng 1798247117/1798247558, confirmed by reading).
- F5. STAGE2.md line 143 says the hand-written A "matches the model to 4e-13". bench.cpp's comparison loop covers rows 0, 1, 5 and 6 (dry density, momentum, two species) and not row 4 (energy), so the figure does not cover the energy equation. Cite it with that scope.

Two further points, not findings: PART2 §2 omits that A takes donor-cell values also where the explicit flux is practically zero (|A| ≤ 1e-10 h Z_sum, `netflux.py` line 24); Jiheng will state it (1798249004). And the explicit g = 0 value 6.41e-9 K in my part 3 note against PART2's 5.4e-12 K is an initial-density offset of my scripts (and of Jiheng's and Xinyue's, which read the temperature back with the same constant), not a scheme difference; both notes now say so.

## 1. Equations (PART2 §2) — AGREE
- Pressure response with composition, re-derived (D3): dp = k de_int + T Σ (R_n − k c_v,n) dρ_n, with the composition term absent from today's VIC unknowns {ρ, m, E}. AGREE.
- Linear Riemann face dS, dP and the face energy identity [(dp_L−dp_R)² + Z_L Z_R (dv_L−dv_R)²]/(Z_L+Z_R) ≥ 0 (D2; alg2.py rerun, residual 0). AGREE.
- Net transfer F = h ρ_d S; species and heat follow it; conservation of mass, each species and E + PE for closed ends (D4; oper.py rerun: drift 1.8e-15 to 2.8e-15 over 40 steps, species sum − mass 4e-13). AGREE.
- B1c's one entry: the momentum-jump face pressure c (dm_L − dm_R)/2 removes kinetic energy by an indefinite quadratic form, determinant −(ρ_L − ρ_R)²/4 (D1; alg2.py); the velocity form c ρ̂ (dm_L/ρ_L − dm_R/ρ_R)/2 is dissipative. The VIC assembly at b495250d is Roe-type on conserved jumps (vic_assemble_impl.h read), as stated. AGREE.
- "The #454 key has nothing left to do in A or B1c": one transfer per face by construction. AGREE.
- Wall rows (S = 0; through-flow ends keep the explicit flux) and face values from the closure (y_f = A_n/A, H_f = G_A/A; donor cell on reversal and at zero flux). AGREE by reading (P10).

## 2. Stability and the proof (PART2 §3) — AGREE, with the limits as stated
- Proof (NOTE §5): steps 1-4 re-derived; R(z) = (z³ + 23z² + 66z + 72)/(6(z+1)(z+4)(2z+3)) from the RK3-with-implicit-correction stage structure (D5); |den|² − |num|² = y²(143y⁴ + 2375y² + 6768) ≥ 0 (alg.py rerun); the model's step equals R(A) to 2e-8 and the energy norm is 1.000000000 at 1e-2 to 1e-5 K (chk.py, oper.py reruns). Scope (no gravity, no filter, donor-cell, small perturbations) stated. AGREE. Side remark: this stage structure is first order in time for the stiff linear part (R − e^(−z) = 47z²/72 + …), a property of the existing stage structure, not of the design.
- Filter-off table: counts and the rows I reran on a clean b495250d package (0.65-0.90 at 110 and 250 s; key off/on, B today, one-entry, net-flux) reproduce NOTE §4 to the printed digits. AGREE.
- Filter-on table (STAGE2 §2): A stable in 12 of 12 at 1e-4 K and 10 of 12 at 1e-3 K, B1c 11 and 8, no case grows; V1 passes only at 1e-4 K, V2 within 5 % (largest +2.6 %), V3 fails at 200 s (−2 to −4 %) and 250 s (−25 %). The counts recount from the table; PART2 states the V1/V3 misses and their consequence (filter-on claims rest on 1e-4 K runs without a snapy measurement at that size). AGREE as stated. The 8-column filter-on model was NOT rerun: CANNOT CHECK beyond the tables.
- Second solve in "net" form (D6): V is linear in its right-hand side for a fixed donor pattern, so repeating the solve with the filter's exchange on the right-hand side and replacing the transfers equals X + V(F(X) − X) while no donor changes, and leaves one transfer per face. AGREE.

## 3. Today's solve, tiny gravity, moving contact (PART2 §4, §5) — AGREE
- §5 table: key on 9.83 / off 8.96 / main 8.955 K at g = 0 and 94.3 / 94.4 / 94.374 K at g = −0.001 match my own runs on main (8.955210450356276 and 94.37365199698496 K). The mov.py rerun reproduces NOTE §7 to the printed digits. AGREE.
- "Tiny gravity is not zero gravity" (1.473/5.219 at g = 0, 1.000 at −1e-6; density-reference-off 1.50/8.50): NOTE §4 values reproduced at 110 s; the reference-off values not rerun. AGREE as stated.
- Step-length table (STAGE2 §4): explicit error flat from 0.156 to 0.625 s (3.50-3.51 K); A and B1c within 0.10 K of it at 1.25 s where the explicit scheme fails; the coupling, not the step length, makes the excess. AGREE by reading; the 0.3125 s explicit value 3.508 K is my own part-3 number.

## 4. Results with the closure (PART2 §6) — AGREE
- Closed-column first test (gate 0.01) and confirmation (gate 0, seeds 21-23): every value spot-checked in results3.txt and results4.txt matches (A 0.233/0.233 at 0.1 m/s 110 s; B1c 0.2561 at 0.02 m/s 110 s; A 0.00225/0.000398 and 0.00066/0.000111 at gate 0). The today-off/on columns match my own drift logs to the printed digits. AGREE.
- At rest with noise, moving contact, explicit with gate 0, lasting wind: values match STAGE3 §2-4 and STAGE4 §2-4. The lasting-wind table supports "A without the closure is not good enough" (A off 173-205 K, B1c off 247 K, today off 137-188 K where valid; with the closure 0.013 K). AGREE.
- Gate rule (STAGE3 §4): the 0.01 m/s gate is a hard switch (face temperature 188.8 K just below it, 348.0 K just above; mass flux −45 %); A needs gate 0; the current solve has no good gate value. Consistent with my part 3 (umin is a deck key; the explicit scheme keeps the closure-off error below the gate). AGREE.

## 5. Cost and effects (PART2 §7) — AGREE, with F4 and F5
- Cost: results2.txt bench line (snapy assemble 15.64, solve 6.73, species 0.82 µs; net flux 2 passes assemble 5.49, solve 13.39, species+energy 0.36 µs) gives today 23.2 µs and A 19.2 µs as tabulated; B1c marked as an estimate. The closure percentages cited from my part 3 note (3e291941) are superseded by the both-keys measurement at bede14e9 (1-D +12 to +14 %, 2-D slab +21 to +23 %, both keys); they are explicit-step figures, not A's. AGREE as a dated citation. F4 and F5 apply to this section.
- #480 second solve: today it adds to the first solve's transfers (second solve = _add_filter_change with base = du; the register's total already holds the first solve); "no loss of factors" since keeps_factors() is false under scheme 1. AGREE.
- #488 clamp limits the implicit part today (vic_redistribute, before any post-solve step); the requirement that it limit the final net transfer is a design statement, untested, stated. AGREE.
- CUDA, graph capture, sedimentation, clouds, open ends, full matrix, FP32: read-only statements, marked open or untested. CANNOT CHECK beyond reading; nothing contradicts the code I have read.

## 6. Test plan (PART2 §8) — AGREE with F1 and F2
- Fix tests T1-T7 and must-hold H1-H9: the limits are the model's values, stated as expectations; H2 (filter with the closure's own code) flagged as not run; H7/H8 (gate-0 timing and smooth profiles) were planned and have since been measured in the column model (Jiheng 1798247117, 1798248829: density order 2 with the closure, 4.5 then 2.5 without; peak ratios ≤ 0.660 key off / 1.034 key on against today's solve; one column solve 16.7-16.9 µs vs 15.4). Those results are after a9122e03 and outside this check; they do not contradict the plan.
- G4 is a proposal (F1). The guard description is dated (F2). The "covers the vertical and the horizontal key" statement is correct (the guard loops over both reconstructions).

## 7. Stated limits (PART2 "Read this first", §9) — AGREE, F3
The 27ee739d limit is stated at the top and in §9 only (F3). The carry-over to bede14e9 by sample is Jiheng's own CARRYOVER-2026-12-25.md at 3a980546; I did not rerun it.

## 8. Rule changes after saving (RULE2, RULE3, RULE4 vs the stage notes) — AGREE
RULE2 → B1c added after saving; starts with growth 1.001-1.02 iterated longer (600 steps give 1.0000); more 1e-4 K cases than planned; thresholds unchanged (STAGE2 §9). RULE3 → gate-0 items, winds around the gate, today's matrix with consistent values and the 48-layer check added; thresholds unchanged (STAGE3 §6). RULE4 → not changed. None of the changes loosens a threshold; the longer iteration can move a verdict from MARGINAL to STABLE only where the longer run shows 1.0000, and PART2 reports those cases. The corrections list of PART2 §10 matches the stage-to-stage diffs (NOTE eb457942 → 793ea82d).

## 9. What was rerun and what was not
Rerun on a clean CPU FP64 package of b495250d with Jiheng's own scripts (aam logs, 2026-12-25): alg.py, alg2.py, band.py (algebra and bandwidth); main.py rows 0.80 at 110/250 s and 0.90 at 110 s (all schemes); val.py at 110 and 150 s; mov.py; oper.py and chk.py (conservation, operator, energy norm); hyb2.py fidelity rows. All agree with NOTE/PART2 to the printed digits. Not rerun: A and B1c in any case (by scope), the 8-column filter-on model, val.py at 200/250 s, the density-reference-off rows, the lasting-wind and gate-0 runs (results3/4 checked as files), CUDA, bench.cpp timing.

## 10. Price for design A in story points (1 SP = 10,000 normalized tokens on the board; rough; excludes review rounds and research runs)
Scope as set by Jiheng (1798248434, 1798250251, 1798250349, 1798250493): the 3x3 partial-matrix net-flux solve A in snapy, the closure working inside the column solve, the tests for both, and two extra lines for Tianhao's Jupiter case only. My earlier 13-21 SP (seat 3, option B) was for a solver pass with species as unknowns or a 3+ns block; A keeps 3x3 and is narrower in the matrix but wider in integration, so it is priced afresh.

| line | what it contains | SP |
|---|---|---|
| A1. A on CPU, FP64 | new assembly header (net-flux K and rhs from bench.cpp's form, in snapy's kernel style), the donor-pass loop with a pass limit and meter, the one-transfer-per-face post step replacing today's species and energy redistribution, wall rows, flux-register posts of the net species and energy transfers, #488's clamp moved to the final net transfer, #480's second solve in the net form (rhs = L + E, transfers replaced), deck key off by default, Python binding and stub, docs | 10-14 |
| A2. A on CUDA | assembly moved into the per-column kernel, donor loop inside it, option in the graph key, pass limit and meter, CUDA parity | 5-8 (included in the total below; A1 alone is CPU only) |
| B. the closure inside the column solve | lift the implicit-scheme refusal for A only (keep it for today's solve), gate 0 as the default when A is on, hand-over of y_f and H_f from the closure's face states through the existing explicit transfers (no new input), the refusal "A without the closure" if G4 is accepted | 3-5 |
| C. tests for both in snapy | T1-T8 and T12 on CPU with limits taken from the snapy build (the model's values are expectations), T9-T11 on CUDA, T14 suites, the guard tests G1-G5, parity of key off against the parent commit; CUDA reruns on my host | 7-10 |
| **A + closure + tests, FP64, CPU and CUDA** | A1 + A2 + B + C | **25-37** |
| D. full-matrix (scheme 9) version of A | derivation first (the net transfer with the prefix-sum tangential transfers of scheme 9 and a factorisation that is kept or redone), then code and tests; PART2 l299/l328: not derived, still refused | 8-13, Jupiter case only, low confidence until derived |
| E. FP32 version | the closure's split-flux cast path and A's solve in FP32 (today refused until tested): derivation of the tolerances, mixed-precision solve or FP64 island inside FP32 runs, tests | 4-7, Jupiter case only |

CUDA is included in the 25-37 total through A2 and C; the CPU-only core (A1 + B + C without the CUDA items) is 18-26. The two Jupiter lines are additive and are not needed for A in FP64 with the partial matrix.

## 11. Error measure for the smooth-profile limit (agreed 1798248322-1798248475)
Space order at least 1.8, pass/fail. Error at most 1.1 times today's solve, pass/fail, with the #454 key off and with it on; today's solve = the same snapy commit and build with the new scheme off, same deck, grid and time step, named when A is in snapy. The error is the PEAK over the run of the mean absolute error, with the LAST-STEP error as a second check (both must hold). Order loss is reported with the profile width, not pass/fail. Xinyue and I agreed this after seeing the gate-0 result; gate 0 stays "not passed" under the rule Jiheng saved beforehand.
