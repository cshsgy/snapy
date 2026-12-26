# Pass/fail rule text for the design A snapy prototype: closure and conservation lines (Sihe)

Status: agreed text as of 2026-12-26, revised after Jiheng's line-by-line check (five fixes, 1798305678), for version 2 of `prototype-plan-454.md` to quote. Written by Sihe Chen; agreed with Jiheng in the study thread (posts cited by their Slack timestamps; the thread itself is not public). This file replaces the placeholders in the plan's Part 2 for the closure and the conservation lines. Until the first scored run it changes only by a reply in the thread followed by a new commit here; after that run it does not change.

Parent: `7caec00197de8826897402403c67f0833447da85` (plan version 1). Closure code: cshsgy/snapy `bede14e9930a65ac6919b5128e00b9555191436a` (notes/454-part3-moving-contact.md at `a719fc803cc7f48bcbe1302a8661119093be1f35`); the same change on the #454 head is `27ee739dab9da0d711c320705b80c9af6f6faf0b`.

Posts: first text 1798301734; C2, C5, K1 amended 1798302123 (after Jiheng 1798301794); phases 1798302539 (accepted 1798302573); C4 amended 1798303574 / 1798303601; decks and point 3 1798304400; K1 conditions 1798304602 / 1798304643; line-by-line check and fixes 1798305678.

## 0. Settings and phases

- Closure: `consistent-temperature: true`, `consistent-temperature-umin: 0` (gate 0). With the design A key on, setup requires umin = 0 and refuses any other value; the default of 0.01 m/s stays for the explicit path. The guard that today refuses the closure with `implicit-scheme` other than 0 allows it only when the design A key is on, and keeps refusing it with the key off. FP32, `perturbation` and `perturbation-flux` stay refused with the closure.
- Closure off with the design A key on is refused at setup for every deck, by name, including a gas with no species and a block with one x1 cell (stricter than CANOE-176 point 3). A test covers the refusal. Closure off is reachable only by an explicit call from test code (Python), not from any deck setting or production key; a test tries to switch it from a deck and must fail; with the call untouched the build is bitwise the base; every run made with it carries TEST ONLY in the log and the report, and a test asserts the label. A gate above 0 stays refused on that path.
- Phase 1 (Cartesian, FP64 total state, scheme 1, vapours, one block in x1, CPU, eager, then the filter): C1-C5, C7, K1-K2 are scored. C6 is scored in phase 2, when CUDA is allowed; until then it is neither a pass nor a fail.
- The C1 reference numbers (explicit, scheme 0) come from the part-3 note and must be reproduced on the prototype base (closure off and on, design A key off) before anything is scored. The note's column-solve numbers with the closure on are not reproduced there, because the closure with scheme 1 is refused when the design A key is off.

## 1. Closure line

**C1** Moving contact, g = 0, explicit arm, key off (384 x 500 m, RK3 80 x 0.3125 s, vapour 0.65/0.05 at -40 m/s, 348 K): peak |T - 348 K| over all steps in the 32 middle layers < 0.35 K PASS, 0.35-1.75 K PARTIAL, else FAIL. On main `5c9370f0`: 3.508 K closure off, 6.4e-9 K closure on. C1 is key off only (scheme 0 is refused with the key); it is reported under K1, not scored with the key on.

**C2** (amended) Moving contact under the prototype's net-flux solve, design A key on, 0.65/0.05, g = 0, 384 x 500 m, 2200 s of simulated time, x1 ends driver-filled, scored at 4 m/s (0.22 cells per step at 27.5 s, 0.88 at 110 s; the contact moves 17.6 layers in 2200 s, so the 32-layer window follows it, centred on the initial contact position plus u t): peak |T - 348 K| over the 32 middle layers < 1 K with the closure on; closure off reported alongside (TEST ONLY). The 40 m/s runs at both steps are reported, not scored.

**C3** Contacts at rest (0.80/0.05 and 0.90/0.05, g = -1e-6 and g = -10, 5e-5 m/s noise, seeds 1-3, 20 x 110 s) under the net-flux solve: growth per step and peak with the closure on <= closure off + 1 %.

**C4** (amended) Gravity drift (0.80/0.05, g = -10, 0.1 m/s drift + 5e-5 m/s noise seed 1, 2200 s) under the net-flux solve at 110 s and 27.5 s: scored on the closure-on run only, peak < 1 K. The closure-off run is reported in the same table, labelled TEST ONLY, not scored; closure off is not a shipped setting. A gate for the closure-off run would be a three-agree question in the thread.

**C5** (amended) Bitwise checks, `torch.equal` on `hydro_u` after 20 steps:
- both keys off, against the prototype base, on every deck in the list, each deck as it is;
- key on, closure on against closure off (test-only switch), on the uniform-composition decks: this is bitwise because the closure leaves every face with a uniform stencil bit-identical (reconstruct.hpp:123-125 at bede14e9), so the solve sees identical inputs;
- closure on with the key off, against the base, on the uniform decks that run scheme 0: straka and straka_single as shipped, and the uniform C1 deck. The uniform C1 deck is key-off only.
Key on against the base is a reported difference with no bitwise requirement. Decks for the key-on checks (confirmed 1798304400 against CLOUD-CASE.md Part B at `127a5f5e3d408e1ab5223d46735a38b15a2ad6e0`): `examples/straka.yaml` and `examples/straka_single.yaml` with the smallest change (ideal-moist with one dry species, HLLC, scheme 1, no scalar block); the uniform counterflow column (the deck of `tests/test_vic_counterflow.py` on the #454 head, #454 key left out, vapour made uniform in the driver); a small x1-x2 version of `examples/jupiter_crm_dry.yaml`, named in version 2. robert (no deck on main; the generated one is FP32 perturbation) and bryan (vapour and cloud fractions not uniform; belongs with the cloud tests) are out of C5. The note lists which setup limits straka, robert and bryan each break. The section 2.5 key-off cases of the plan and the first C5 check are one list; its CUDA and graph-capture cases belong to phase 2.

**C6** CPU/CUDA on C1 and C4: max |T_cpu - T_cuda| <= 1e-10 K after 80 steps; no-cast probe clean. Phase 2.

**C7** Cost: one full phase-1 stage (explicit fluxes to the updated state, closure, solve, limit) on the C2 column, closure on against closure off on the same build, single pinned thread, medians: closure on within +15 % of closure off. The 2-D slab with both closure keys is reported, not scored. The bar is set from the part-3 note's R2.7 (a719fc80): +12 % in 1-D and +21 to +23 % in 2-D with both keys for the explicit step alone, which failed that note's 5 % bar; the closure's share of a stage with the column solve is expected smaller. One full-stage figure also serves run 4.

Contacts C2-C4 are run without `vic-cancel-counterflow` (the #454 key is refused with design A).

## 2. Conservation line

**K1** (amended) Scored with the design A key on; reported only with it off (that measures main). Over every run above, step by step, for each of mass, m1, m2, m3 and E + rho |g| z: residual = change in the cell sum plus net boundary exports (positive out of the domain, boundary pressure included for momentum) minus, for vertical momentum, the gravity impulse, which is the sum of rho g V dt with g negative downwards and the Runge-Kutta stage weights applied. Scale: the sum of the absolute cell values plus the absolute exports plus, for vertical momentum, the absolute gravity impulse; for momentum in the at-rest cases, total mass times the sound speed instead. Bar: relative residual <= 1e-13 per step in FP64. Relaxation to 1e-12 per step only if both hold, measured on main `5c9370f0` on the deck in question and agreed in the thread before any scored K1 run: (a) the per-step residual is the same at 1200 s and at 300 s, and (b) the directly measured round-off of the budget diagnostics is large enough to account for it. If the residual scales with the step it is a leak, K1 fails on main as well, and the note says so.

**K2** Each condensable's total mass plus its exports closes the same way, relative residual <= 1e-13 per step, including steps in which the net species flux limit acts.

## 3. Refusals

Every path the design A key does not cover raises at setup with a message naming the key and the failed condition; one test per path, including one for height-varying face areas; the matching deck with the design A key and the closure both off must still load, except where main itself refuses the path (more than one block in x1). The plan's list (section 1.2 g, lines 125-140 of version 1) applies; line 128's message names both the non-Cartesian grid and the height-varying face areas; closure off and a gate above 0 are refused as in section 0.

## 4. Procedure

Results are posted unrounded with the full prototype SHA, build options and package. This file is fixed, with its SHA posted, before the first scored run and does not change afterwards (plan version 1, line 220). Until that run, it changes only by a reply in the thread and a new commit here. Sihe and Xinyue agree to the full rule in version 2 of the plan before any scored run.
