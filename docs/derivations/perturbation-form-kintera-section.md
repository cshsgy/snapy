# Lane 3 (kintera): moist increments about a hydrostatic reference

Section draft for `docs/derivations/perturbation-form.md` (author of the kintera part: Sihe). Source read at kintera `e34f5753` and snapy `2a731e3f`; revised after kintera #164 (merged as `ece88148`) and #165 (merged as `134aabb906651e0d509b3d9af4860529a8809f69`) and Jiheng's lane-3 verdict on #419 (items F1–F6). Symbols: species index i over dry air and every vapor/cloud; reference column quantities carry subscript h and depend on z only; primes are departures stored in the working dtype.

## 3.1 Rows and the energy that is stored

Stored rows: ρ_i' = ρ_i − ρ_i,h(z) for every species (dry air included), momentum ρu, and E' with

    E' = e' + ρ|u|²/2,     e' = e − e_h,     e = Σ_i ρ_i (c_v,i T + u0_i),     e_h = Σ_i ρ_i,h (c_v,i T_h + u0_i).

u0_i is kintera's internal-energy offset at T = 0 (`ThermoY::u0`, J/kg; the latent heat is the difference of the u0 of a vapor and its cloud). ρ' = Σ_i ρ_i'. Taking E' (not E + ρ'gz) follows point (a) of the brief; the face-mass gravity work books the potential energy, and e' is what the thermodynamics needs. With the reference static and the species rows all stored as departures there is no `total_u()` round trip in a stage, and the saturation adjustment leaves E' unchanged (3.4). What SNAPy hands kintera is the energy departure without the kinetic energy, de = e' = E' − ρ|u|²/2, formed by SNAPy in the working dtype before the call (kintera's `forward_increments` takes rho and e, never the momentum rows); the reference it hands with it is the FP64 master, e_ref = e_h and rho_ref = ρ_i,h as the builder stored them (kintera refuses reference rows that are not float64, thermo_y.cpp:341), so only de and drho are working-dtype inputs. The FP32 rounding of de is ε₃₂·max(|E'|, KE), which the adjustment sees as an energy error of that size: in a condensing Bryan cell |E'| is set by the thermal perturbation (ρ c_v T' ≈ 1.4e3 J m⁻³ for 2 K) and the condensate's latent term (ρ q_c L ≈ 2.5e3 J m⁻³ at 1 g kg⁻¹), so the error is ≈ 2e-4 to 5e-4 J m⁻³, far above the KE part alone (½ρw² ≈ 50 J m⁻³ at 10 m s⁻¹, ε₃₂·KE ≈ 6e-6 J m⁻³); a column at rest cannot exercise that subtraction, so 3.7 (v) moves the column.

Today's `dynamics.anomaly` differs in two ways the new mode removes: only IDN and IPR are anomalies while species rows are totals (`IdealMoist::perturbations` builds `drho` as `u[species] − species0`), and the whole computation is upcast to FP64 (`stored.to(kFloat64)`).

## 3.2 Pressure increment: the existing helper is already the right form

For a constant-c_v ideal mixture p = Θ·G/C with

    Θ = Σ_i ρ_i c_v,i T = e − Σ_i ρ_i u0_i   (thermal energy without offsets),
    G = Σ_{i ∈ gas} ρ_i R_i,    C = Σ_i ρ_i c_v,i.

Split each as reference plus increment, Θ = Θ_h + ΔΘ, G = G_h + ΔG, C = C_h + ΔC, with

    ΔΘ = e' − ρ|u|²/2 ... (E' − KE) − Σ_i ρ_i' u0_i,    ΔG = Σ_{gas} ρ_i' R_i,    ΔC = Σ_i ρ_i' c_v,i.

`kintera::eval_const_cv_pressure_delta(Θ_h, G_h, C_h, ΔΘ, ΔG, ΔC)` returns exactly

    p' = [ΔΘ (G_h + ΔG) + Θ_h ΔG − p_h ΔC] / (C_h + ΔC),     p_h = Θ_h G_h / C_h,

which is p − p_h without ever forming p from totals. Every term is a product of one reference quantity and one increment (or two increments), so in FP32 the rounding is relative to the perturbation scale: δp' ≈ 3 ε₃₂ · max(|ΔΘ| G_h, Θ_h |ΔG|, p_h |ΔC|)/C_h. The reference arrays Θ_h, G_h, C_h, p_h are FP64 values cast once (3.6); the only reference-only product inside the helper, p_h = Θ_h G_h/C_h, is multiplied by ΔC/(C_h+ΔC) ≪ 1, so its FP32 rounding (≈ 0.01 Pa for p_h = 10⁵ Pa) enters scaled by that ratio.

Consequence for the interface question Cheng will rule on: the pressure helper needs no new signature. The perturbation mode calls it with increments that are the stored rows directly (no `− species0`), in the working dtype, with the reference triple precomputed. What is missing is the temperature counterpart (3.3) and an increment-returning adjustment (3.4).

## 3.3 Matching temperature increment

T = Θ/C, so

    T' = T − T_h = (ΔΘ − T_h ΔC) / (C_h + ΔC),

again products of a reference and an increment only. Proposed helper, same style as the pressure one (8 lines):

    inline torch::Tensor eval_const_cv_temperature_delta(thermal0, cv0, dthermal, dcv)
        { return (dthermal - thermal0 / cv0 * dcv) / (cv0 + dcv); }

(T_h = thermal0/cv0 is a reference-only quotient; pass T_h precomputed if the caller has it, to avoid one FP32 division of reference quantities.) T' is what the saturation step (3.4) and the sedimentation/limiter code of the snapy lane consume; the totals T = T_h + T' are formed only where kintera's tables need an absolute temperature (log svp, 3.4), in FP64 under option A.

## 3.4 Phase change at fixed E': return species increments

`ThermoY::forward(rho, intEng, yfrac)` solves the UV problem (`equilibrate_uv`): at fixed internal energy and volume, find T and the composition on the saturation manifold. Because u0 carries the latent heat, a reaction extent ξ_j moving mass between a vapor and its cloud changes T but not e. In the perturbation mode e' is therefore unchanged by the adjustment, and the only outputs needed are the species increments

    Δρ_i = μ_i Σ_j ν_ij ξ_j,     ρ_i' ← ρ_i' + Δρ_i,     E' unchanged,     (p', T') recomputed from 3.2–3.3.

The kernel already works in reaction extents (the KKT step solves for ξ from the residual log Σ_products − log svp(T), `equilibrate_uv.h` ~L430–470), so "returning increments" is an API change, not a solver change.

Where FP32 totals would lose the digits: the residual is a difference of logarithms of totals, log c_v + log(RT) − log svp(T). Evaluated from FP32 totals ρ_v = ρ_v,h + ρ_v' it carries ε₃₂·ρ_v,h in absolute vapor mass, which swamps a small ρ_v'. Two ways to avoid that:

* Option A (ruled for round 1, CANOE-79; merged as kintera #164 `ece88148` and #165 `134aabb9`): `ThermoY::forward_increments(rho_ref, e_ref, drho, de, warm_start)` upcasts the FP32 departures to FP64 (exact), forms totals in FP64 (ρ_h rows are FP64 in the reference store), runs the existing FP64 `equilibrate_uv`, and returns Δρ_i cast once to the working dtype. As merged (#165): the increment is (y_after − y_before)·ρ; a cell whose species increments are all at or below 4096 ε₆₄ of its density comes back exactly zero (a round-off flush per cell, so a flushed cell stays mass-neutral; a genuine increment that small is deferred to a later step, not lost); a NaN increment is kept with its cell, never flushed to zero; the cached reference increment of closure (ii) is matched by value and keyed on the solve mode, the species-thermo digest and the solver settings (`uv_solver`, `ftol`, `max_iter`), so a solver change re-runs the equilibration refusal. Known gaps filed on main, outside #165: a NaN *energy* departure leaves the cell unchanged and returns exact zero (kintera#166); kkt returns exact zero for supersaturations below ~7e-11 kg m⁻³ with one condensate and ≥1e-9 kg m⁻³ with two (kintera#167), so lane 3 reads `auto`. The increment's error is ε₃₂|Δρ_i| plus the FP64 solve's own tolerance (below), relative to the increment, not to ρ_v,h. bryan.yaml's `ftol: 1e-8` stays meaningful because the solve is FP64. Cost: one FP64 adjustment per step at the last stage (`meshblock_advance.cpp` (6)); it is outside the Straka speed gate (dry) and Bryan has no speed gate in round 1. The `eb` sub-path (packed fluid cells) goes through the same entry.
* Option B (follow-up if lane 2 finds the adjustment on the critical path): an FP32 kernel with the residual in perturbation form, log(ρ_v) = log ρ_v,h + log1p(ρ_v'/ρ_v,h) and log svp(T_h + T') − log svp(T_h) from the stored derivative, with the reference residual r_h(z) = log(ρ_v,h R T_h) − log svp(T_h) precomputed in FP64. Every term evaluated in FP32 is then O(perturbation) with relative precision ε₃₂. About 80 more lines inside `equilibrate_uv.h`/`partition_uv_state`; not in the 150 budget together with option A.

### 3.4a Rest with a reference that holds condensate (rev 3: as ruled, CANOE-79, Cheng 1796752632)

Option A forms totals as ρ_h + ρ′ in FP64 and runs the existing solve once per step, after the last stage (outside a stage), returning the species increments cast once to the working dtype. At rest ρ′ = 0 exactly, so the solve sees the reference column itself; it returns exactly zero only if that column is a fixed point of the same solve, which an equilibrated column is only to round-off (`uv-solver: auto` runs `equilibrate_uv_partition` first, which puts the vapor of every cloudy cell at saturation at a temperature solved to 64 ε·scale on the energy residual and never reads `ftol`). The ruling fixes the closure and the setup rule:

* Closure (ii), the default: `forward_increments` evaluates the reference column's own increment once per reference (same solve, FP64, same inputs bit for bit), caches it per cell, and returns Δρ_i minus that cached value. At rest the deterministic kernel reproduces the cached result and the returned increment is exactly zero in both dtypes, on CPU and CUDA. Ruled (Cheng, 12-08 21:09 EST, ruling 2): lane 3's write-back skips every cell whose returned increment is exactly zero and writes a NaN increment (NaN is not zero), so a stored −0.0 survives a step in a cell the solve did not change and Moist Gate 1 stays bitwise; the kintera side is unchanged by this.
* The reference is equilibrated once with the same solve: kintera exposes `ThermoY::equilibrate_reference(rho_ref, e_ref)` (FP64 in, FP64 rows out, dry row unchanged, cell mass kept to round-off), and lane 1's builder calls it once at setup on the column it builds from the deck profile, before the column is cast and stored (hand-off: the entry point is kintera's, the call is the builder's, so the stored reference and its cached increment come from one solve on one machine; the restart carries the equilibrated column, so no re-equilibration on restart).
* Setup refusal: at the first call for a reference, `forward_increments` refuses, naming the reason and the number, a reference whose own increment exceeds the bound; value max |Δρ_i,h|/ρ_h ≤ 4096 ε₆₄ (`kintera.reference_increment_bound` = 9.1e-13), the maximum taken over every cell and species row of the column, so the message reports the column maximum, not the offending cell (thermo_y.cpp:378–386 at 134aabb9); accepted by lane 3 and recorded in the note. `equilibrate_reference` itself checks only dtype and shape (thermo_y.cpp:415–430); it never applies the bound. Measured, not assumed (the fourth test prints and asserts these on every run): the re-equilibration noise, a second `equilibrate_reference` on the output of the first, max |Δρ_i|/ρ over the column, is 4.7e-17 (`auto`) and 3.1e-18 (KKT) on the shallow column (T 279–300 K, vapor up to 3 % of ρ, cloud 1 g m⁻³) and 3.5e-16 (`auto`) / 3.6e-18 (KKT) on the deep cold-top column (32 cells, 300 → 200 K, dry density 1.1 → 0.1 kg m⁻³, saturated with 0.1 g m⁻³ of cloud, a 1e-5 vapor trace at the top), i.e. at most 1.6 ε₆₄: the solve's fixed point is reproduced to round-off. A column that is analytically saturated but was never passed through the solve (vapor at the Antoine svp of the constructed T) is first adjusted by 8.1e-14 of ρ under `auto` (≈ 365 ε₆₄, the T solve's tolerance expressed in vapor), which is what the first bound of 64 ε₆₄ refused; with the builder equilibrating first, as ruled, 64 ε₆₄ would suffice by 40×, and 4096 ε₆₄ sits 2600× above the measured noise while still accepting an analytic column fed without the equilibration step. A real adjustment is far above either (1e-6 relative supersaturation moves the vapor row by ≈ 1e-8 of ρ; the 30 % supersaturated test column by ≈ 1e-1). Blind spot (Zoey): the bound is relative to the cell density, so a trace row at 1e-6 of ρ can move by up to ≈ 1e-6 of its own value without being refused; acceptable for round 1 and stated here with the number. Lane 1 reports the same ratio on the cache rows after the FP32 cast and after a restart once the builder calls the function.
* Tolerance floor: 64 ε of the solve's dtype, inactive under A; bryan.yaml stays at 1e-8.
* Before the kintera PR is READY it carries the exact-moist-rest test in FP32 and FP64 on CPU and CUDA (3.7 (ii)), alongside the increment test. Done: #164 (`ece88148`) and #165 (`134aabb9`) carry tests/test_perturbation_increments.py, 35 cases (CPU + CUDA), reviewed on both.
* Signed zero against Moist Gate 1 (Jiheng's verdict, F2), ruled: option (b). The gate stays bitwise; it is not loosened to equal-to-zero. Lane 3's write-back skips every cell whose returned increment is exactly zero (the per-cell flush of #165 makes that cheap and the rows then stay bit for bit); a NaN increment is not zero and is written. It takes effect with kintera v2.7.0 (the release carrying #165) as snapy's floor, and Zoey's snapy PR carries a test that a stored −0.0 row survives a step in a cell the solve did not change; kintera's own tests are unchanged (closure (ii) still returns a bitwise-zero increment at rest).
* Option B (the FP32 kernel with the residual in perturbation form) is a follow-up after round 1, with Zoey's derivation as its spec.

Zoey's sedimentation rule (upwind-cell condensate totals, CANOE-78) separately needs a condensate-free reference or fallout off for an exactly-zero rest; that is lane 3's gate, not kintera's.

## 3.5 Tolerances FP32 can meet

* `ftol` in `dynamics.equation-of-state.kintera` is the log-svp tolerance `logsvp_eps` of the active-set test (`|log Σ_products − log svp| > logsvp_eps`). In FP32 a logarithm of an O(10⁵ Pa) quantity has resolution ε₃₂·|ln| ≈ 1.2e-7 × 12 ≈ 1.4e-6, so an FP32 solve cannot certify 1e-8: it either oscillates in the active set or returns status 2 (the kernel already notes "Float32 summation can oscillate above a fixed absolute tolerance" for the temperature loop and floors that at max(1e-4 K, 8 ε_T T)). Under option A the solve is FP64 and 1e-8 stays. For option B, floor the tolerance in the kernel as `phase_equilibrate_tp` already does (`target = max(log1p(ftol), 4 ε_T)`): `logsvp_eps = max(ftol, 64 ε_T)` (Zoey's constant, matching the kernel's own energy tolerance) → 7.6e-6 in FP32, 1.4e-14 in FP64; one line, and bryan.yaml needs no change. The floor applies to the dtype of the solve: under option A the solve is FP64 and the floor is inactive.
* The UV energy residual tolerance is already dtype-aware: 64 ε_T · max(|h0|, Σ terms) (`equilibrate_uv.h` L158–L172); in FP32 that is ≈ 7.6e-6 relative to the internal energy, i.e. ≈ 1.5 J m⁻³ for e ≈ 2e5 J m⁻³, or ≈ 2 mK in T. Fine for option B's residual, too coarse if a caller compared totals.
* Temperature loop: max(1e-4 K, 8 ε_T T) — 1e-4 K dominates in both dtypes.

## 3.6 dtype table and error budget (kintera calls)

| quantity | dtype | formed where | FP32 rounding, Straka (p' ≈ 10² Pa) | Bryan (condensing column) |
|---|---|---|---|---|
| ρ_i,h, Θ_h, G_h, C_h, p_h, T_h, e_h | FP64 master kept for the kintera call (rho_ref, e_ref); a copy cast once to the working dtype at setup serves the helpers of 3.2–3.3 | reference builder (lane 1) | 0 inside a stage | 0 |
| ρ_i', E' | working dtype | state | — | — |
| ΔΘ, ΔG, ΔC | working dtype | sums over species rows | ε₃₂·|ΔΘ| ≈ 1e-5 Pa-equivalent | same |
| p' (3.2) | working dtype | helper | ≈ 3 ε₃₂·p'·(G_h/C_h factor ~1) ≈ 4e-5 Pa | thermal0·ΔG term: Θ_h ≈ 2.5e5 J m⁻³, ΔG = R_v Δρ_v ≈ 0.46 J m⁻³ K⁻¹ per g kg⁻¹ → ≈ 130 Pa, rounding ≈ 2e-5 Pa |
| T' (3.3) | working dtype | helper | ε₃₂·T' ≈ 1e-6 K | same |
| Δρ_i (3.4, option A) | FP64 solve, cast once | adjustment, last stage | n/a (dry) | ε₃₂·|Δρ_i| + 64 ε₆₄ e: ≈ 1e-7 relative to the increment |
| T, p totals for log svp | FP64 (option A) | inside the adjustment | n/a | exact to FP64 |

Forming ΔΘ = E′ − KE − Σρ_i′u0_i in FP32 adds ε₃₂·max(|E′|, KE, |Σρ_i′u0_i|): for Bryan's condensing updraft the energy terms dominate (|E′| and the latent sum ≈ 1e3 to 4e3 J m⁻³, as in 3.1) → ≈ 2e-4 to 5e-4 J m⁻³, i.e. ≈ 1e-4 to 2e-4 Pa, while the KE part alone (w ≈ 10 m s⁻¹, ρ ≈ 1 kg m⁻³, KE ≈ 50 J m⁻³) would give only ≈ 6e-6 J m⁻³; Zoey's per-stage figure of ≈ 3e-4 Pa for p′ bounds the whole stage (reconstruction and flux included) and is the number the note should carry; the helper entries above are the kintera share of it.

For comparison, the current anomaly path forms p from totals in FP64 and casts p' at the end; forming p' from FP32 totals would cost ε₃₂·p_h ≈ 0.01 Pa per evaluation, 10³× the entries above, which is the reason for the increment form.

## 3.7 Tests (one per promise, proposal for Cheng's ruling on where they live)

* kintera: `test_perturbation_increments` — (i) p' and T' from the helpers on FP32 perturbation inputs against the FP64 totals difference: |δp'| ≤ 8 ε₃₂·max(|ΔΘ|G_h, Θ_h|ΔG|, p_h|ΔC|)/C_h over a column of Bryan-like states (promise: the increments carry FP32 precision relative to the perturbation); (ii) `forward_increments` on perturbation rows against `forward` on FP64 totals: |Δρ_i(A) − Δρ_i(ref)| ≤ 4 ε₃₂ |Δρ_i| + 64 ε₆₄ ρ_i (promise: the adjustment returns the same increments and leaves e' unchanged). A control row in (i) shows the naive FP32 totals difference missing the tolerance by ~10³, so the test fails on the subtraction form.
* kintera, as implemented (tests/test_perturbation_increments.py, one function per promise): (i) `test_increments_match_fp64_difference` (the helpers, incl. a sub-ulp row); (ii) `test_reference_column_returns_zero` (exact zero at rest, solver × dtype × warm start × device, first and second call: the CANOE-79 READY condition); (iii) `test_perturbed_column_matches_fp64` (the adjustment's increments against the FP64 totals path, dry row zero, mass-neutral, a sub-ulp vapor departure); (iv) `test_unequilibrated_reference_refused_then_equilibrated` (a 30 % supersaturated reference is refused with the reason named; `equilibrate_reference` returns an accepted column, dry row and cell mass kept, exact zero at rest after it). The FP32 totals-difference control is a measurement in the PR body, not a test.
* (v) moving-column test (Jiheng's verdict, F3), proposed: the perturbed column of (iii) (nonzero species and energy departures) with a prescribed velocity field (w up to 10 m s⁻¹, u up to 20 m s⁻¹): SNAPy forms E' with that kinetic energy and de = E' − KE in the working dtype, calls `forward_increments`, and the increments are compared against the FP64 totals path of (iii): |Δρ_i(A) − Δρ_i(ref)| ≤ 4 ε₃₂ |Δρ_i| + 64 ε₆₄ ρ_i + |∂Δρ_i/∂e|·ε₃₂·max(|E'|, KE) (the last term is the rounding of de = E' − KE in the working dtype carried into the solve, with |∂Δρ_i/∂e| measured from the FP64 path by a finite difference in e). Control row: de formed without subtracting KE fails the bound by orders of magnitude. Zero departures would be useless here: the flush makes any FP32 outcome exact zero.
* (vi) NaN cases: a NaN species departure comes back as NaN in the species rows with the dry row 0 (in #165); a NaN energy departure returns exact zero today (kintera#166, open): under ruling 2 the write-back skips exact-zero increments, so until #166 lands a NaN energy departure would be read as an untouched cell; the SNAPy side therefore asserts finite energy before the call.
* snapy (Zoey's PR), written as specifications: Bryan against the stock FP64 deck (input: the stock Bryan deck key-off vs key-on with the reference column; assertion: the gate-4 thresholds of SNAPy 3.6 over the test's 100 steps; the 1000 s gate-4 run is a measurement reported in the PR body, not a ctest); the conserved limiter and floors act on totals formed from perturbation rows (input: a column with one cell driven below the density floor and one with negative condensate; assertion: the repaired totals equal the key-off repair bitwise, the departure rows carry the difference). Both decks need `dynamics.perturbation: true`, `equation-of-state: ideal-moist` and a `reference-column`. Matrix for every SNAPy test above: device × dtype = {CPU, CUDA} × {FP32, FP64}, four cells each, CUDA cells skipped with a named skip where no device is present. Step counts, proposed: the limiter test runs one step (the repair acts within a step); the Bryan parity runs 100 steps at the deck's dt. Key-off parity, named: `test_perturbation_key_off_parity`: the same decks with `dynamics.perturbation` absent are bitwise equal to main at the pin after 1 and after 100 steps, on the four cells of the matrix.

Admission and refusal for lane 3 (the analogue of lane 5's list): admitted in round 1 is `dynamics.perturbation` with `ideal-moist`, a `dynamics/reference-column`, Cartesian geometry and gravity along −x1 (lane 1's refusal list in hydro.cpp: no `anomaly`, no `perturbation-flux`, no other EOS, no other geometry); reaction-free species lists pass through (kintera indifferent). Refused until ruled: moist decks on the old anomaly keys (`dynamics.anomaly`, `perturbation-flux`), and moist decks on the spherical key (lane 5 is dry); neither has a ruling, and the note should say so rather than leave them implied. Not admitted in round 1: option B and any FP32 solve (the adjustment is the FP64 solve of option A only). Where the refusals surface: the setup refusal of 3.4a is the TORCH_CHECK in `forward_increments` on the first call for a reference (thermo_y.cpp:378–386 at 134aabb9); `equilibrate_reference` raises only on dtype and shape (thermo_y.cpp:415–430) and never applies the bound. For the refusal to surface at setup rather than at the first step, someone has to make that first call at setup. Lane 1 today (perturbation-core at cc802e35, Xinyue): the builder calls `equilibrate_reference` twice in `initialize` (meshblock.cpp:438 on the deck column, :445 on the stored column as a check) and raises its own TORCH_CHECK (:446–451) comparing the column maximum of |Δρ_i|/ρ with `kReferenceIncrementBound`, before any stage and outside CUDA graph capture; nothing in SNAPy calls `forward_increments` yet, so kintera's own refusal and cache fill would happen in lane 3's first stage call. Agreed with lane 1: the builder, right after that equilibration, calls `forward_increments(rho_ref, e_ref, zeros, zeros, warm_start=false)` once with the same FP64 rows and energy that lane 3 passes in a stage (zero departures, the call the rest test makes); it fills the per-reference cache, raises kintera's refusal as the block's initialization error with the column maximum and the bound, and stays outside capture. Restart: the column is loaded from the file and neither the equilibration nor the check runs again (lane 1), but kintera's cache is per process, so the builder's `forward_increments` call also runs on the restart path. Capture: kintera's cache-hit test uses `torch::equal`, which reads back to the host and invalidates a CUDA graph capture even when the cache is already filled (probe on the L40S, torch 2.10: cudaErrorStreamCaptureInvalidated); kintera#169 keys the cache on storage identity and version instead, and until it lands a captured stage cannot contain the `forward_increments` call. A reference cast to FP32 before the call is refused by kintera itself ("the reference rows must be float64", thermo_y.cpp:341), so an FP32-cast reference is a refused call, not a silent precision loss.

## 3.8 Line budget (net source lines, kintera, ≤ 150)

| item | lines |
|---|---|
| `eval_const_cv_temperature_delta` in eval_uhs.hpp | 8 |
| `equilibrate_reference` + the setup refusal (CANOE-79) | ≈ 25 |
| `ThermoYImpl::forward_increments` (+ decl, + eb packed path reuse) | 60–75 |
| cached reference increment for closure (ii): one species array per cell, filled at setup by one FP64 solve | 10 |
| python binding (two defs) | 10 |
| option-B logsvp_eps floor (one line, only if B is taken) | 1 |
| total, as proposed | ≈ 90–105 |
| as merged: #164 `ece88148` (ruled count: net src lines, no blank or comment-only lines; python/ bindings not under src) | +78 (78 added, 0 removed) |
| as merged: #165 `134aabb9` (same count) | +14 (25 added, 11 removed) |
| lane 3 kintera, merged so far | 92 net src lines |
| open: #170 (kintera#169, capture-safe reference cache; head `cc99dee3`) | +48 (54/−6) against main `134aabb9`; 140 of the 150 if it merges |

Counting rule, ruled (Cheng, 12-08 21:09 EST, ruling 3): lane budgets and the 2,000-line total count net lines under src (added minus removed against the lane's base), without blank lines and comment-only lines; tests and docs are not counted; each PR body states its count and the command that produced it, and the note carries the roll-up. The numbers above come from `git diff -U0 <base>..<head> -- src`, counting the `+`/`−` lines that are not blank and do not start with `//`, `/*` or `*`. Roll-up against the campaign's 2,000 total so far: lane 1 433 (Xinyue's count against main 2a731e3f, stage path included; to be restated under the ruled rule in her PR body) + lane 3 kintera 92 merged = 525; lane 3 snapy, lane 2, lane 4 and lane 5 are added as their heads are posted.

Both interface options for Cheng: (1) separate entry points (`forward_increments`, `eval_const_cv_temperature_delta`), existing `forward` and `eval_const_cv_pressure_delta` untouched — this is the proposal; (2) extend `forward` with an optional reference-rows argument that switches it to increment mode — saves ~15 lines of declaration but changes a signature snapy's anomaly path already calls, against "the existing paths stay as they are".

## Kintera reference and release state

* kintera main carries #164 (`ece88148`, `equilibrate_reference`, `forward_increments`, the setup refusal) and #165 (`134aabb9`, exact-zero untouched cells, NaN kept, solver-keyed cache). Released: kintera v2.7.0 = main `944b5b24` (12-08 21:25 EST, on PyPI), carrying #164, #165 and #168 (CI/autotag only); it does not carry #170 (capture-safe reference cache, open at `c4a45da8`), so a captured stage cannot contain the `forward_increments` call until #170 merges and is released. CANOE-89 is satisfied by v2.7.0: lane 1's PR raises snapy's kintera floor to 2.7.0 and every lane installs 2.7.0 instead of building from source.
* snapy consumers must rebuild against that release or source: both PRs changed `ThermoYImpl`'s private layout.

## Open points for the note

* Reference species rows ρ_i,h(z): lane 1's reference builder must provide them (today `species_ref()` exists only on the anomaly path, as the initial species column). With condensate in the reference (a saturated column), ρ_cloud,h ≠ 0 enters C_h and the log residual r_h.
* Whether the sedimentation flux of the snapy lane takes cloud totals ρ_c,h + ρ_c' at the faces or the departure only; kintera is indifferent, but the face work must see the same mass flux once (brief, lane 3).
