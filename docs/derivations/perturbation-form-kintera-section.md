# Lane 3 (kintera): moist increments about a hydrostatic reference

Section draft for `docs/derivations/perturbation-form.md` (author of the kintera part: Sihe). Source read at kintera `e34f5753` and snapy `2a731e3f`; nothing run yet. Symbols: species index i over dry air and every vapor/cloud; reference column quantities carry subscript h and depend on z only; primes are departures stored in the working dtype.

## 3.1 Rows and the energy that is stored

Stored rows: ρ_i' = ρ_i − ρ_i,h(z) for every species (dry air included), momentum ρu, and E' with

    E' = e' + ρ|u|²/2,     e' = e − e_h,     e = Σ_i ρ_i (c_v,i T + u0_i),     e_h = Σ_i ρ_i,h (c_v,i T_h + u0_i).

u0_i is kintera's internal-energy offset at T = 0 (`ThermoY::u0`, J/kg; the latent heat is the difference of the u0 of a vapor and its cloud). ρ' = Σ_i ρ_i'. Taking E' (not E + ρ'gz) follows point (a) of the brief; the face-mass gravity work books the potential energy, and e' is what the thermodynamics needs. With the reference static and the species rows all stored as departures there is no `total_u()` round trip in a stage, and the saturation adjustment leaves E' unchanged (3.4).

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

* Option A (proposed for round 1, fits the 150-line budget): `ThermoY::forward_increments(rho_h_rows, drho_rows, e_prime, ke, ...)` upcasts the FP32 increments to FP64 (exact), forms totals in FP64 (ρ_h rows are FP64 in the reference store), runs the existing FP64 `equilibrate_uv` on the cells that need it, and returns Δρ_i cast once to the working dtype. The increment's error is ε₃₂|Δρ_i| plus the FP64 solve's own tolerance (below), relative to the increment, not to ρ_v,h. bryan.yaml's `ftol: 1e-8` stays meaningful because the solve is FP64. Cost: one FP64 adjustment per step at the last stage (`meshblock_advance.cpp` (6)); it is outside the Straka speed gate (dry) and Bryan has no speed gate in round 1. The `eb` sub-path (packed fluid cells) goes through the same entry.
* Option B (follow-up if lane 2 finds the adjustment on the critical path): an FP32 kernel with the residual in perturbation form, log(ρ_v) = log ρ_v,h + log1p(ρ_v'/ρ_v,h) and log svp(T_h + T') − log svp(T_h) from the stored derivative, with the reference residual r_h(z) = log(ρ_v,h R T_h) − log svp(T_h) precomputed in FP64. Every term evaluated in FP32 is then O(perturbation) with relative precision ε₃₂. About 80 more lines inside `equilibrate_uv.h`/`partition_uv_state`; not in the 150 budget together with option A.

### 3.4a Rest with a reference that holds condensate (flagged by Jiachen, 1796745195)

Option A forms totals as ρ_h + ρ′ in FP64 and runs the existing solve. At rest ρ′ = 0 exactly, so the solve sees the reference column itself and returns exactly zero increments only if that column is a fixed point of the same solve. If the cached reference saturation residual r_h(z) = log(ρ_v,h R T_h) − log svp(T_h) is nonzero (the reference was not equilibrated under kintera's own svp and tolerance), option A as written returns the reference's own adjustment as a nonzero Δρ_i every step and breaks gate 1 for moist rest. Two closures, both cheap:

* (ii) default (revised after Zoey's check, 1796745810): `forward_increments` evaluates the reference column's own increment once at setup (same solve, FP64, same inputs bit for bit), caches it per cell, and returns Δρ_i minus that cached value. At rest the call sees ρ_h + 0 = ρ_h exactly, the deterministic kernel reproduces the cached result, and the returned increment is exactly zero regardless of r_h or of the solver's tolerance. Costs one extra solve at setup and one cached species array.
* (i) advisory: lane 1's reference builder may equilibrate the column once with `ThermoY::forward` at build time so the cached increment is small. It cannot replace (ii): with `uv-solver: auto` (Bryan's single H2O reaction qualifies) kintera runs `equilibrate_uv_partition` first, which sets the vapor of every cloudy cell to saturation at a temperature solved to 64 ε·scale on the energy residual and never reads `ftol`; re-running it on its own output moves T within that tolerance, so an equilibrated reference is a fixed point only to round-off. The KKT path returns conc unchanged when no reaction is active (`first == 0`), but (ii) does not rely on either behaviour.

Option B carries r_h explicitly in its residual, so it only needs (ii) in the form "subtract r_h", which is already part of its definition. The moist rest gate therefore reads: with closure (ii) the species increments are exactly zero at rest in both dtypes; the dynamics' own rest (ρ′ = 0 kept by zero flux and zero source) is lane 1's gate. Either way the rest gate for moist columns must state which closure the deck uses; Zoey's sedimentation proposal (cloud totals at the faces) separately needs a condensate-free reference or fallout off for an exactly-zero rest, which is a lane-3 snapy matter.

## 3.5 Tolerances FP32 can meet

* `ftol` in `dynamics.equation-of-state.kintera` is the log-svp tolerance `logsvp_eps` of the active-set test (`|log Σ_products − log svp| > logsvp_eps`). In FP32 a logarithm of an O(10⁵ Pa) quantity has resolution ε₃₂·|ln| ≈ 1.2e-7 × 12 ≈ 1.4e-6, so an FP32 solve cannot certify 1e-8: it either oscillates in the active set or returns status 2 (the kernel already notes "Float32 summation can oscillate above a fixed absolute tolerance" for the temperature loop and floors that at max(1e-4 K, 8 ε_T T)). Under option A the solve is FP64 and 1e-8 stays. For option B, floor the tolerance in the kernel as `phase_equilibrate_tp` already does (`target = max(log1p(ftol), 4 ε_T)`): `logsvp_eps = max(ftol, 64 ε_T)` (Zoey's constant, matching the kernel's own energy tolerance) → 7.6e-6 in FP32, 1.4e-14 in FP64; one line, and bryan.yaml needs no change. The floor applies to the dtype of the solve: under option A the solve is FP64 and the floor is inactive.
* The UV energy residual tolerance is already dtype-aware: 64 ε_T · max(|h0|, Σ terms) (`equilibrate_uv.h` L158–L172); in FP32 that is ≈ 7.6e-6 relative to the internal energy, i.e. ≈ 1.5 J m⁻³ for e ≈ 2e5 J m⁻³, or ≈ 2 mK in T. Fine for option B's residual, too coarse if a caller compared totals.
* Temperature loop: max(1e-4 K, 8 ε_T T) — 1e-4 K dominates in both dtypes.

## 3.6 dtype table and error budget (kintera calls)

| quantity | dtype | formed where | FP32 rounding, Straka (p' ≈ 10² Pa) | Bryan (condensing column) |
|---|---|---|---|---|
| ρ_i,h, Θ_h, G_h, C_h, p_h, T_h, e_h | FP64 → cast once to the working dtype at setup | reference builder (lane 1) | 0 inside a stage | 0 |
| ρ_i', E' | working dtype | state | — | — |
| ΔΘ, ΔG, ΔC | working dtype | sums over species rows | ε₃₂·|ΔΘ| ≈ 1e-5 Pa-equivalent | same |
| p' (3.2) | working dtype | helper | ≈ 3 ε₃₂·p'·(G_h/C_h factor ~1) ≈ 4e-5 Pa | thermal0·ΔG term: Θ_h ≈ 2.5e5 J m⁻³, ΔG = R_v Δρ_v ≈ 0.46 J m⁻³ K⁻¹ per g kg⁻¹ → ≈ 130 Pa, rounding ≈ 2e-5 Pa |
| T' (3.3) | working dtype | helper | ε₃₂·T' ≈ 1e-6 K | same |
| Δρ_i (3.4, option A) | FP64 solve, cast once | adjustment, last stage | n/a (dry) | ε₃₂·|Δρ_i| + 64 ε₆₄ e: ≈ 1e-7 relative to the increment |
| T, p totals for log svp | FP64 (option A) | inside the adjustment | n/a | exact to FP64 |

Forming ΔΘ = E′ − KE − Σρ_i′u0_i in FP32 adds ε₃₂·KE: for Bryan's updraft (w ≈ 10 m s⁻¹, ρ ≈ 1 kg m⁻³) KE ≈ 50 J m⁻³ → ≈ 6e-6 J m⁻³, i.e. ≈ 2e-6 Pa; Zoey's per-stage figure of ≈ 3e-4 Pa for p′ bounds the whole stage (reconstruction and flux included) and is the number the note should carry; the helper entries above are the kintera share of it.

For comparison, the current anomaly path forms p from totals in FP64 and casts p' at the end; forming p' from FP32 totals would cost ε₃₂·p_h ≈ 0.01 Pa per evaluation, 10³× the entries above, which is the reason for the increment form.

## 3.7 Tests (one per promise, proposal for Cheng's ruling on where they live)

* kintera: `test_perturbation_increments` — (i) p' and T' from the helpers on FP32 perturbation inputs against the FP64 totals difference: |δp'| ≤ 8 ε₃₂·max(|ΔΘ|G_h, Θ_h|ΔG|, p_h|ΔC|)/C_h over a column of Bryan-like states (promise: the increments carry FP32 precision relative to the perturbation); (ii) `forward_increments` on perturbation rows against `forward` on FP64 totals: |Δρ_i(A) − Δρ_i(ref)| ≤ 4 ε₃₂ |Δρ_i| + 64 ε₆₄ ρ_i (promise: the adjustment returns the same increments and leaves e' unchanged). A control row in (i) shows the naive FP32 totals difference missing the tolerance by ~10³, so the test fails on the subtraction form.
* snapy (Zoey's PR): Bryan against the stock FP64 deck at 1000 s per gate 4; the conserved limiter and floors act on totals formed from perturbation rows.

## 3.8 Line budget (net source lines, kintera, ≤ 150)

| item | lines |
|---|---|
| `eval_const_cv_temperature_delta` in eval_uhs.hpp | 8 |
| `ThermoYImpl::forward_increments` (+ decl, + eb packed path reuse) | 60–75 |
| cached reference increment for closure (ii): one species array per cell, filled at setup by one FP64 solve | 10 |
| python binding (two defs) | 10 |
| option-B logsvp_eps floor (one line, only if B is taken) | 1 |
| total | ≈ 90–105 |

Both interface options for Cheng: (1) separate entry points (`forward_increments`, `eval_const_cv_temperature_delta`), existing `forward` and `eval_const_cv_pressure_delta` untouched — this is the proposal; (2) extend `forward` with an optional reference-rows argument that switches it to increment mode — saves ~15 lines of declaration but changes a signature snapy's anomaly path already calls, against "the existing paths stay as they are".

## Open points for the note

* Reference species rows ρ_i,h(z): lane 1's reference builder must provide them (today `species_ref()` exists only on the anomaly path, as the initial species column). With condensate in the reference (a saturated column), ρ_cloud,h ≠ 0 enters C_h and the log residual r_h.
* Whether the sedimentation flux of the snapy lane takes cloud totals ρ_c,h + ρ_c' at the faces or the departure only; kintera is indifferent, but the face work must see the same mass flux once (brief, lane 3).
