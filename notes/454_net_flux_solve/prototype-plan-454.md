# Snapy prototype of design A: code plan and draft pass/fail rule

Status: **preparation only**. No prototype code exists, nothing was run for this document, and no writer has been named. Part 2 is a **draft**. #454 stays on hold.

> **Status of this version**
>
> - **Draft, version 1, evidence planning only.** No prototype code exists and no scored run has been made. The writer, the seats and the dates are Xi's to set.
> - **Possible scale error in the column scripts** (section 1.3): two mean-flow terms, 4 times too large in stage 2 and 1.5 times in stage 3. This is a **hypothesis under test**. Do not rely on the moving-contact, drift, lasting-wind and L9 numbers until it is settled.
> - **The closure and conservation lines are placeholders.** Sihe's lines (given on 2026-12-26, under discussion) replace them in version 2.
> - **Cheng has not decided the run order or the Jupiter case.** The working order is contact runs first.
> - Items that are not public are left out and marked "left out here".

## Sources

Every citation has a letter, then a path and lines. The letter fixes the commit.

| Letter | Repository and full commit | What it is |
|---|---|---|
| **M** | chengcli/snapy `5c9370f02d5034fec7521b1c0c0f11aec6ca56de` | main, read live on 2026-12-26, not moved |
| **N** | jihenghu/snapy `0910954f50e2e5050a5729560431cb4c04a921b9` | design A text and column scripts, folder `notes/454_net_flux_solve/`; branch `pr454-net-flux-solve`, not moved |
| **C** | cshsgy/snapy `bede14e9930a65ac6919b5128e00b9555191436a` | Sihe's closure code |
| **K** | chengcli/snapy `b495250d46ffa780a8ea830daa4243a84991971e` | head of #454, used only as a pattern for a deck key |
| **S** | cshsgy/snapy `810fc254da014aca5cafe37d1d7413d2389140b1` | Sihe's check, `notes/454-part2-check.md` |
| **T** | patch version 2, SHA-256 `e69e861a052c351e80c409c16187a6a5571808bbc7c11e3260a2f9a6e783bf1c` | Tianhao's species test patch, read in full. Version 1 has the double count and is not used here |

Jupiter values are the public ones in [chengcli/snapy#496](https://github.com/chengcli/snapy/issues/496).

## Read this first

1. **Cheng's Jupiter runs and the list of refused paths conflict.** The #496 case is a cubed sphere with scheme 9, FP32 in perturbation form, clouds and CUDA. Design A is derived and tested only for scheme 1, FP64, Cartesian geometry and vapours. A prototype that refuses the untested paths cannot run that case. I suggest two phases (section 1.4).
2. **The column scripts appear to have a scale error in Runge-Kutta stages 2 and 3.** Found by reading, not by running. Two mean-flow terms are too large by 4 in stage 2 and by 1.5 in stage 3 (section 1.3). They vanish at rest, so the results at rest are not affected. The moving-contact, drift and wind numbers may change. This should be settled before anything is ported.
3. **"Closure" in PART2.md means Sihe's face-density closure,** not the #456 budget register (section 1.1).

---

# Part 1. Code plan

## 1.1 What "closure" and "gate 0" mean

Exact text, N `PART2.md`:

> line 16: "The closure" is Sihe's `consistent-temperature` at cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b`. The closure results apply to that commit only. A sample carries over to `bede14e9930a65ac6919b5128e00b9555191436a`, see CARRYOVER-2026-12-25.md.

> line 17: "Gate" is the closure's speed limit, `consistent-temperature-umin`. "Peak" is the largest |T - 348 K| over all steps, "last" the value at the last step, both in the 32 layers around the contact.

> line 87: The closure sets the face density `rho_f = p_f/(R(y_f) T_f)`. The Riemann solver turns the faces into explicit transfers of mass A, species A_n and energy G_A. The closure's formula does not change.

> line 91: The gate is 0.

**Which meaning the text supports:** the face-density closure, used at every speed above zero. It is a change to the reconstructed face values. Nothing in these lines refers to a budget. "The closure on, at gate 0" (line 7) is a required setting of design A.

The #456 budget is a different thing. That PR settles condensates in a split step, and its guide asks users to account for the moved mass when they compare flux-register budgets (chengcli/snapy `c30dc092e3eab42669f50991309250335ff002dc`, `docs/user_guide/column_settling.rst`). It is bookkeeping, not a face value. Part 2 needs such a balance as a *check* (section 2.6), whichever meaning Cheng had in mind. Cheng should confirm which one the request meant.

One detail in the code: the test is `max(|u_L|, |u_R|) > umin`, with a strict sign (C `src/recon/reconstruct.cpp:362`). At gate 0 a face with exactly zero speed on both sides is therefore left uncorrected.

## 1.2 Piece by piece

"Column code" is the scripts at N. "Patch" is T.

### a) Species on the net mass flux

| | |
|---|---|
| Changes in snapy | The species transfer after the solve: M `src/implicit/vic_redistribute_impl.h:94-228`, called through `src/implicit/vic_kernels.h:213-251`, and the register update in `src/implicit/implicit_hydro.cpp:820-911` |
| Today | The implicit part of the transfer takes its species from the donor *cell* and is added to the explicit species flux, so one face can carry two opposing transfers |
| Column code provides | `F_n = y_n,f F` with one direction per face, repeated until the directions settle: N `two.py:54-126`, `bench.cpp:54-65` |
| Patch provides | Species on the net flux with reconstructed face values, a way to hand the face states over from the reconstruction (M `src/hydro/hydro_forward.cpp:756-761` is where they are final), and the pattern for rewriting the register's species rows |
| Missing | The transfer inside the solve; the limit on the net flux as in N `PART2.md:208-244`. The patch uses a three-pass fallback instead, which can still leave a cell short |

### b) Energy on the net mass flux

| | |
|---|---|
| Changes in snapy | The energy row of the matrix, M `src/implicit/vic_assemble_impl.h:45-224`, and the cell update, `src/implicit/vic_redistribute_impl.h:257-277`, which today takes the energy change straight from the matrix |
| Column code provides | `G = H_f F` in the solve and in the final update: N `two.py:104`, `bench.cpp:54-65` |
| Patch provides | Nothing. It leaves the solved energy unchanged |
| Missing | **Energy reference.** The solve runs with the internal-energy offsets removed (M `src/hydro/hydro.cpp:616`, restored at `:664`; formula in `src/eos/ideal_moist.cpp:69-84`), but the register's energy row includes them. `G_A` needs the sum of offset times `A_n` taken out before the solve and put back after it. **Tangential momentum** is missing from A (N `PART2.md:626`). It needs the explicit flux's own value on same-direction faces, the donor cell elsewhere, its kinetic energy in H, and its share in the limit |

`A`, `A_n` and `G_A` must be read after the whole of `PositivityLimiter::apply` (N `PART2.md:241`; M `src/hydro/flux_positivity.cpp:257-281`) and before the diffusion post at M `src/hydro/hydro_forward.cpp:1157`, which adds energy that no mass carries.

### c) Pressure response to composition

| | |
|---|---|
| Changes in snapy | Operands of the matrix, M `src/implicit/implicit_hydro.cpp:402-437` and `src/implicit/vic_kernels.h:26-45`, and the assembly in `vic_assemble_impl.h` |
| Column code provides | The term `T sum_n (R_n - k cv_n) drho_n` (N `PART2.md:48-71`, `two.py:104`). The blocks stay 3x3 for any number of gases (N `PART2.md:75`) |
| Patch provides | Nothing |
| Missing | Clouds. PART2.md says the same formulas apply with a zero gas constant: derived, not run (N `PART2.md:649-656`). snapy already treats condensates that way in `species_enthalpy` (M `src/eos/ideal_moist.cpp:341-360`) |

### d) Sihe's closure at gate 0

| | |
|---|---|
| Changes in snapy | Bring over C `src/recon/reconstruct.cpp:204-208,265-266,321-378`, `src/recon/reconstruct.hpp`, `src/recon/well_balanced_x1.cpp:213-218`, `python/csrc/pyrecon.cpp` and its test. The branch starts at M |
| Column code provides | Results with the closure on at gate 0, from the older commit `27ee739d` with a sample repeated at C |
| Patch provides | Nothing |
| Missing | The guard at C `src/hydro/hydro.cpp:49-76` refuses the closure whenever `implicit-scheme` is not 0. It must allow design A and keep refusing today's column solve. The default gate is 0.01 m/s (C `src/recon/reconstruct.hpp:126-130`), so with A either the default becomes 0 or a gate above 0 is refused. This changes Sihe's code and needs Sihe's agreement |

### e) Reversed-face and near-zero-face rules, side by side

A face is *reversed* if the net flux runs against the explicit flux. It is *near zero* if `|A| <= 1e-10 h (Z_L + Z_R)` (N `PART2.md:89`).

| Rule | Ordinary faces | Reversed and near-zero faces | Status (N `PART2.md:102-109`) |
|---|---|---|---|
| **D** (old rule) | species and heat of the explicit flux | donor cell | provisional |
| **P** | species and heat of the explicit flux | reconstructed face values | tested, not chosen |
| **B** | reconstructed species and matching heat | reconstructed face values | tested, not chosen |
| K | heat of the explicit flux with reconstructed species | reconstructed | **withdrawn**; do not port |

- Column code provides all of these in one function (N `two.py:136`), so they can share one kernel with a rule argument.
- The patch provides reconstructed species on every face, close to B for species only. Tianhao's test switch (details left out here) is an extra switch that is in neither posted patch. It has to come from Tianhao and should stay in Tianhao's test build.
- Missing: the reconstructed face states must be passed to the solver for P and B. Rule D does not need them.

### f) Deck key, off by default

- Suggested key: `integration/vic-net-flux: off | donor | flux-recon | recon`, for off, D, P and B. The name is proposed.
- Changes: allowed keys at M `src/implicit/implicit_hydro.cpp:33-37`, options at `src/implicit/implicit_hydro.hpp:29-50`, the graph key at `src/mesh/stage_executor.cpp:780-816`, the Python binding `python/csrc/pyimplicit.cpp`, `python/snapy/implicit.pyi` and `docs/user_guide/configuration.rst`.
- Pattern: #454 does the same for its own key, with one list of requirements checked early (K `src/implicit/implicit_hydro.cpp:26-45,113-136`, `src/mesh/meshblock.cpp:215-217`).
- Off must mean the present code path is taken unchanged. The new solve should be a separate kernel stage, not branches inside the current one.

### g) Paths to refuse at first

| Path | Why | Where it shows |
|---|---|---|
| Graph capture (`execution: cuda-graph`) | not tested; donor directions change between steps | today a refused case falls back to eager with a warning, and is an error only with `execution-strict` (M `src/mesh/stage_executor.cpp:172-179,851-872`) |
| Vertical decomposition (more than one block in x1) | no coupling across blocks | already refused, M `src/hydro/hydro.cpp:601-604` |
| Cut cells, mapped terrain | not derived | M `src/mesh/meshblock_eb.cpp:524,544-557` |
| Non-Cartesian grids | face areas that vary with height are not derived | M `src/implicit/implicit_hydro.cpp:391-396` |
| Native sedimentation | settling enters the register before the solve | M `src/hydro/hydro_forward.cpp:797-801` |
| FP32 and the perturbation form | closure refuses both; A is not derived for them | C `src/hydro/hydro.cpp:49-76` |
| Schemes other than 1 | scheme 9 needs a full-matrix form that is not derived | N `PART2.md:188,649-656` |
| Diffusion | its energy is in the register before the solve | M `src/hydro/hydro_forward.cpp:1157` |
| Passive scalars | carried with a separate mass correction | M `src/hydro/hydro.cpp:540-565` |
| `anomaly`, `perturbation-flux`, `non_hydrostatic` below 1, `x1-mass-covariance`, x1 flux disabled | they change the pressure, mass or flux that A assumes | not tested |
| Equation of state other than ideal-moist, Riemann solver other than HLLC | not tested | column runs used these two |
| x1 ends that are neither reflecting nor driver-filled | open ends not derived | N `PART2.md:81-83` |
| Closure off, or gate above 0 | open: proposal G4 (N `PART2.md:697`) | choice O6 below |
| #454's key together with A | A leaves the key nothing to do | N `PART2.md:77` |

Condensates should also be refused in the first step, then allowed in phase 2.

### h) With #480's second solve

- **Today:** the second solve handles only the filter's change and is *added* to the first (M `src/hydro/hydro.cpp:567-590`).
- **Design A needs:** the same solve repeated with the filter's change added to the right-hand side, and its transfers must **replace** the first ones (N `PART2.md:648`; `two.py:160-165`).
- **How:**
  1. Before the first solve, save the explicit increment L and the explicit transfers A, A_n, G_A and tangential momentum.
  2. First solve gives X1 and transfers F1.
  3. The filter gives its change. The second solve starts from L plus that change and gives X2 and F2.
  4. Add X2 - X1 to the increment. Do not overwrite it: Coriolis and metric sources have been added in between (M `src/hydro/hydro_forward.cpp:1568-1597`).
  5. Post F2 - F1 to the register, so that it ends at F2.
- **Avoiding version 1's double count:** version 1 added the earlier increment to a value that already contained it. Here the content that the limit may use is always built from the saved L plus the filter's change, never from the running increment. A test should compare that content with an independent sum in both solves.
- The patch adds nothing for the solve itself; version 2 only shows the corrected content for its own fallback.

## 1.3 Possible scale error in the column scripts

**What the code does.** One stage is called with `h = w2*dt`, where w2 is 1, 1/4 and 2/3 in the three stages (N `two.py:173`). The explicit transfer A is at the full `dt` (N `two.py:46`), and so are the increments X; the state changes by w2 X.

**What follows.** A density change X in the donor cell changes the transfer by `h u X`. The scripts use `Br = h*S0`, with `S0 = A/(h rho_d)`. That equals `dt u`, not `h u`. The momentum term with `A1` has the same excess: it should carry `w2 A`.

| Stage | w2 | Terms too large by |
|---|---|---|
| 1 | 1 | correct |
| 2 | 1/4 | 4 |
| 3 | 2/3 | 1.5 |

**Where:** N `two.py:89-91`, `netflux.py:51-56`, and `S0`, `br` and `mv` in `bench.cpp`. The formula in N `PART2.md:48-71` is right if A means the mass moved during h.

**What it can affect.** The terms are zero without mean flow, so the rest tests stand. T3, T4 and T5, L9 and the comparison of rules in wind may change in either direction. The conservation results do not depend on it, because the final update uses single face transfers. It does not explain the error made in the first stage, where the terms are correct.

**Not confirmed by a run.** Suggested test: correct the terms in a copy, repeat T3, T4, T5 and L9 for D, P and B, and compare. If confirmed, PART2.md needs a correction before Sihe's check and the recommendation rely on those numbers.

## 1.4 Phases

| Phase | Allows | Serves |
|---|---|---|
| **1** | Cartesian, FP64 total state, scheme 1, vapours, one block in x1, CPU, eager; then the filter | contacts at rest and moving |
| **2** | CUDA; condensates; the cubed-sphere grid | contacts on CUDA, cost, Jupiter |
| Later | FP32, scheme 9, graph capture, settling, cut cells | production |

For Jupiter I suggest **FP64, total state, scheme 1**, not the #496 configuration. Main and Tianhao's test build must then be run again in that same configuration, because #496's numbers are for FP32 and scheme 9. I have not checked that the restart file can be converted. By reading, the patch does not depend on the scheme, but it has not been run with scheme 1.

The build order (contacts first) differs from Cheng's list (Jupiter first). Scored runs can still be reported in Cheng's order.

## 1.5 Smallest first step

1. Settle section 1.3 in the column code.
2. Write **one per-column kernel in a new header, `vic_net_flux_impl.h`, with no connection to the hydro step**. Input: one column's state, explicit increments and explicit transfers. Output: new increments and one net transfer per face. `bench.cpp` at N is already close to this and uses snapy's own block solver.
3. Test it against `two.py` on the same saved inputs, at rest and with wind, stages 1 to 3: agreement to 1e-12 relative (proposed). Then the limit tests K1 to K7 (N `PART2.md:705-714`).

It changes no existing file except the test list, so nothing in snapy can change. The next step connects it for phase 1 with rule D and checks T6, H1 and H3.

## 1.6 Main risks

1. The scale error in section 1.3 changes the column results that support the recommendation.
2. The Jupiter configuration differs from what A supports. Phase 2 needs new derivation for face areas and a first test with clouds.
3. Mixing energy references, or reading A at the wrong place, gives an error that conserves energy and is easy to miss.
4. The second solve and the register: replacing instead of adding touches code shared with the current scheme.
5. The clamps that today's transfer uses, and their meters (M `src/implicit/implicit_hydro.cpp:724-749`; `src/mesh/meshblock_redo.cpp:59-60,152-171`), have no meaning with A. A counter for short cells is needed (N `PART2.md:716`).
6. Large implicit steps with strong wind: a known limitation of 8.5 and 11.0 K stands (N `PART2.md:456-481`).

## 1.7 Size of the work

| Group | Files | Functions or parts |
|---|---|---|
| New kernel | 1 new header, `vic_kernels.h`, `implicit_dispatch.hpp/.cpp/.cu` | assembly, direction loop, limit, final update; one new stage in the CPU and CUDA dispatch |
| Solver class | `implicit_hydro.cpp/.hpp` | key parsing, `forward_stage`, register post, workspace |
| Hydro step | `hydro.cpp`, `hydro.hpp`, `hydro_forward.cpp` | `_solve_increment`, `_add_filter_change`, capture of A and face states, closure guard |
| Closure | `reconstruct.cpp/.hpp`, `well_balanced_x1.cpp`, `pyrecon.cpp` | existing code from C |
| Mesh | `stage_executor.cpp`, `meshblock.cpp`, `meshblock_eb.cpp`, `meshblock_redo.cpp` | graph key, refusals, counter |
| Interface | `pyimplicit.cpp`, `implicit.pyi`, `configuration.rst` | key and text |
| Tests | about 3 new files and `tests/CMakeLists.txt` | kernel, column cases, refusals |

That is about 20 existing files and 4 new ones. Phase 1 on CPU leaves out the `.cu` file. Sihe's price in story points is unchanged and not re-estimated here.

---

# Part 2. DRAFT pass/fail rule

**DRAFT. Nothing below is agreed unless it says so. The final text must be fixed, with its SHA-256 posted, before the first scored run and not changed afterwards.**

Common to all groups:

- **Candidates:** D, P and B. Also today's solve with the new key off. Tianhao's test build and test switch are run as references, labelled "test build, not design A".
- **Results:** pass, fail, or invalid. A run that stops, or in which a step is rejected and redone, is reported as such and not left out.
- **Same conditions:** all candidates use one commit, build, deck and restart. Only the key changes.
- A candidate passes a group only if every required run passes. No tuning between runs.

## 2.1 Group 1: Jupiter cloud mass and flux diagnosis

**Runs:** CFL 0.15, 0.3, 1.0 and 1.5 (1.5 with #480), hours 24 to 144, scored over hours 96 to 144 as in #496. Public values, in 1e16 kg:

| CFL | 0.15 | 0.3 | 1.0 | 1.5 |
|---|---|---|---|---|
| main | 8.32 | 8.76 | 11.26 | 13.54 |
| test build | 7.79 | 7.79 | 7.77 | 7.75 |

| Check | Limit | Source |
|---|---|---|
| J-a, cloud mass at each CFL | within 1 % of 7.79 | **proposed, waits for Xi** |
| J-b, largest minus smallest of the four | at most 1 % of their mean | proposed |
| J-c, total mass of each vapour against the same build at CFL 0.15 | within 0.5 % | proposed; #496 gives 0.15 % for the test build and up to 4.9 % for main |
| J-d, mean upward H2O flux at CFL 1.0 against 0.3 | within 5 % | proposed; #496 gives 8.3e-6 to 18.7e-6 for main |
| J-e, faces with two opposing species transfers | none | required by T6, N `PART2.md:671` |

- **Flux diagnosis:** report the H2O flux split into the explicit part and the implicit part, and the net mass flux, as #496 does. Also report the number of reversed and near-zero faces, since that is where D, P and B differ.
- **Run-to-run spread:** repeat one case from a restart changed at round-off level. If the spread exceeds 0.5 %, the 1 % limits cannot decide and the group is undecided.

**The reference is uncertain.** 7.79 comes from the test build, one of the schemes being compared. Extending main's own values to a zero time step gives 7.88 (straight line through CFL 0.15 and 0.3) or 7.90 (curve through 0.15, 0.3 and 0.5, using 9.37). These are 1.2 to 1.4 % above 7.79, so they fall outside a 1 % limit. This is my arithmetic on public numbers, not a run. Also, 7.79 belongs to FP32 and scheme 9. I recommend J-b as the main check, and J-a against a reference rerun in the prototype's configuration.

## 2.2 Group 2: contacts at rest and moving, CPU and CUDA

| Check | Case | Limit | Source |
|---|---|---|---|
| T1 | at rest; 0.65, 0.80, 0.90 over 0.05; g = 0 and -10; 110 to 250 s; 40 steps | peak <= 0.05 K, nothing rejected | N `PART2.md:666` |
| T2 | T1 at -10 with the filter, 8 columns | same | `:667` |
| T3 | 0.65/0.05 at -40 m/s, 1.25 s steps, 25 s; g = 0, -0.001, -10 | peak <= 0.3 K | `:668` |
| T4 | closed-column drift, 384 layers, all 8 cases | peak and last <= 0.1 K | `:669` |
| T5 | lasting wind, 27.5 and 44 s | valid, peak <= 0.1 K | `:670` |
| K1 to K7 | limit on the net flux | as written there | `:705-714` |
| L3 to L8 | whole runs around the limit, off and on | as written there | `:723-728`, **proposed** |
| L9 | windy thin layer | see below | `:729`, **proposed** |
| H8 | smooth profiles, gate 0 | order >= 1.8; error <= 1.1 times the same build with the new scheme off, #454 key off and on, at the peak and at the last step | `:744`, agreed with Sihe and Xinyue |
| H4 | CUDA against CPU, one step of T2, T3 and T4 | 1e-11 relative | `:740`, **proposed** |

- "With the #454 key on" in H8 needs a build that contains #454, which is on hold. A private merge would do.
- T5 fills its x1 ends from the driver. The prototype needs that exception in its refusal list.
- On CUDA all of T1 to T5 are run, not only H4. The same limits apply (proposed).
- Peak and last temperature error are always reported, also for passes.

**L9 in full** (N `PART2.md:729`, all columns):

> | L9 (**proposed**) | heat and species of a face must belong together: a layer of 1e-8 vapour in 0.05 gas, 8 layers above the 0.80/0.05 contact, wind of `20 tanh((i - j)/2)` m/s blowing out of layer j, 384 layers, 110 and 27.5 s, 2200 s (case `em` in `rule_k/cases.py`). Valid only if the explicit species limiter cuts a gas on at least one face | contact temperature error: peak <= 3 K, last <= 1 K | passes: 1.91 / 0.26 and 2.47 / 0.09 K |

**Status:** L9 stays **proposed** until its limits are ratified before the snapy build, by three in agreement in the thread or by Cheng, with the ratification cited (S `notes/454-part2-check.md:116`). It is reported but does not decide until then.

## 2.3 Group 3: temperature in the Jupiter case

The global mean profile is a weak test. In #496 it changes by at most 0.084 K in the cloud levels while the cloud mass changes by tens of percent. (A second example: value not public, left out here.) I propose three quantities, on every model level between 12.7 and 0.77 bar, averaged over hours 96 to 144, each against the same build at CFL 0.15:

| Check | Quantity | Limit |
|---|---|---|
| Te-a | area-mean temperature | <= 0.1 K at every level (weak; kept as a floor) |
| Te-b | zonal-mean temperature, root mean square over latitude | <= 2 times the run-to-run spread |
| Te-c | area-mean temperature where cloud is present, and where it is not, separately | <= 2 times the run-to-run spread |

All three limits are **proposed**. The spread comes from the repeated case in 2.1. Its size is not known, so Te-b and Te-c have no value in kelvin yet; it must be measured on main before scoring. Also report the drift of total energy.

## 2.4 Group 4: cost of a full stage

- **Timed:** one complete stage, from explicit fluxes to the updated state, including the closure, the solve, the limit, the filter and the second solve. Also one full step, and the implicit part alone. Output, start-up and the first 10 steps are left out.
- **Compared:** main; the prototype with the key off; D, P and B; each with the filter off and on. The closure alone is timed separately.
- **Machines:** CPU with one pinned thread, and CUDA with a synchronisation before each clock reading.
- **Repeats:** at least 20 rounds, with the programs in rotating order in every round. One program is included twice; the difference between its two copies is the noise.
- **Load:** record it before and after each round. Give median and spread. Compare only within one session (N `PART2.md:628`). If the two copies differ by more than 2 % (proposed), the session is invalid and is repeated.

| Check | Limit | Source |
|---|---|---|
| Implicit stage, CPU and CUDA | <= 1.5 times today | N `PART2.md:743` |
| Full stage, closure included | <= 1.25 times today | proposed |
| Key off against main | within the noise of the two copies | proposed |

Background only: on a quiet machine the column solve took 15.4 us today and 14.21 us with A, or 14.59 us with the limit (N `PART2.md:592-609`). These are column kernels, without tangential momentum. No full stage and no CUDA time has been measured (`:642`).

## 2.5 Key off

Bitwise equal to the parent commit, on CPU and CUDA, with the filter on and off (H3, N `PART2.md:739`). Include one case each with the cubed sphere, FP32, scheme 9 and graph capture, since the shared code changes (added here, proposed). All existing tests must pass.

## 2.6 Conservation

| Quantity | Check | Limit | Source |
|---|---|---|---|
| Total mass, each species, total energy | closed columns, T1 to T4 | drift <= 1e-12 relative | H1, N `PART2.md:737` |
| The same with exports | content change plus what left through the ends and through any limiter or floor equals zero | 1e-12 relative | proposed |
| Vertical momentum | change equals wall pressure plus gravity | 1e-12 of the summed magnitudes | proposed |
| Horizontal momentum | Cartesian, no drag: total unchanged | 1e-12 relative | proposed |
| Species against total | species transfers sum to the net transfer on every face | 1e-13 relative | T6, `:671` |

The register must agree with the state after the *second* solve too. Snapy's boundary budget (M `src/diagnostics/budget.cpp:327,348`) can supply the exports. This check would also serve if Cheng meant the budget register by "closure".

## 2.7 Refusals

Each path in table 1.2 g stops with an error that names the key and the reason, before the first step. One test per path. The matching deck with the key off must still load. For graph capture this needs an explicit error, because today such a case runs eager with a warning.

## 2.8 Limits chosen after seeing column results

- **H8:** agreed after the gate 0 result, which did not pass its own saved rule.
- **L9:** set after the results; still proposed.
- **T1 to T5, H1:** written into the test plan after column results were known (N `STAGE2.md:180-183` gives the first version beside the results). Some of the numbers were fixed before the later runs they judged, for example 0.3 K for T3 in N `RULE3.md:28`. For the snapy build, treat all of them as informed by results.
- **H4, L3 to L8:** marked proposed in PART2.md.
- **Every limit marked "proposed" above** was written with the column results and #496 known.

If the scale error is confirmed, the "A" values behind T3, T4, T5 and L9 change. The limits should then stay as they are and not be refitted.

## 2.9 Open choices

| | Choice | Recommendation | Decides |
|---|---|---|---|
| O1 | Who writes the prototype | none from me | Xi |
| O2 | Meaning of "closure" | face-density closure at gate 0; budget as a check | Cheng |
| O3 | Correct the column code before porting | yes | me; Sihe rechecks |
| O4 | Jupiter configuration | FP64, total state, scheme 1, with main and the test build rerun | Cheng, with Tianhao on the deck |
| O5 | Cloud-mass reference and limit | J-b first; 1 % against a rerun reference | Xi |
| O6 | Refuse A without the closure, and a gate above 0 | refuse both in the prototype | Sihe and the team |
| O7 | Which face rules to build | D, P and B behind one key | Xi; Cheng for the final rule |
| O8 | Tianhao's test switch | separate test build only | Tianhao |
| O9 | Ratify L9 | before the first snapy build | three in agreement, or Cheng |
| O10 | Graph capture | error, not a fallback, while the key is experimental | Xi |
| O11 | Temperature limits | as in 2.3, once the spread is measured | Xi, with Tianhao |
| O12 | Full-stage cost limit | 1.25 times today | Cheng |
| O13 | Contacts built before Jupiter | yes | Cheng |

## 2.10 Not checked

- Nothing was built or run. The scale error, and that P and B will behave like the test build in the Jupiter case, are conclusions from reading.
- The equations for face areas that vary with height, and for tangential momentum, are not written down yet.
- Whether the #496 restart can be converted to FP64 total state.
- Whether the closure commit still merges cleanly once other open PRs land.
- Whether condensates work with the closure. PART2.md has no such run.
