# Cause of rule D's 8.5 K and 11.0 K peak temperature errors: runs, measure, criterion

Saved before any diagnostic run. Column model `two.py`, SHA-256 0a79c94d14a881977339e32d9dec316e7d038893e2efcf180ade9b482aed175c (local commit 190c958f), rule D, closure on, one-pass limit on, 384 layers of 500 m, CPU, FP64.
**Seen before saving:** the saved records and the bit-identical reproduction of D (8.523 and 10.983 K) and of the reference; peak place by step; D's cut and limit counts (explicit limiter cuts in 8 of 15 solves, one-pass limit acts in 11 of 15); saved peaks of B, P and V. No run with a switch.

Cases: G10 = `mv:.95:.05:-10:40:11.25:5` (8.5 K), G0 = `mv:.95:.05:0:40:11.25:5` (11.0 K). Water 0.95 below, 0.05 above, 348 K on both sides, uniform 40 m/s upward, 5 steps of 11.25 s, 0.9 layer per step.

## Measure (unchanged from the record)
Peak error = largest |T - T_ref| at the five step ends within 32 layers of the contact's exact position. T_ref = snapy's explicit scheme, closure on, no net-flux solve and so no one-pass limit; snapy's explicit limiter is switched on in it; same grid; 0.3125 s. Smaller-step runs are compared at the same five times. In G0 the exact temperature is 348 K everywhere, so |T - 348| is a second, reference-free measure.

## Valid run
Finite; pressure and density positive; no gas below -1e-14 of the density after any solve, stage or step; conservation 1e-13. An invalid run is reported and not counted.

## Runs, one change each
- E: explicit limiter's cuts undone (withheld gas put back into the flux with its donor's heat and momentum, nothing else changed). Check: the build's own switch (eos limiter off, which also removes floors).
- O: one-pass limit off. EO: both.
- P, B: other rule on reversed and near-zero faces (P), on all faces (B). P against D is the test of H4. Also E, O, EO on P and B.
- Ladder: D with 11.25/m s, m = 1, 2, 3, 4, 6, 9, 12, 18, 36.
- Reference: 0.15625 and 0.078125 s; cuts counted in it; smallest |T(z) - T_ref(z')| for z' within 2 layers (position shift).
- DC: donor-cell reconstruction instead of WENO5, against its own reference. Same large step and same implicit solve, but at 0.9 layer per step a donor-cell flux should not overdraw a layer. It changes the reconstruction too, so it is supporting evidence, not a single removal.
- Wind 10, 20, 30, 40 m/s at the same 11.25 s: same acoustic step, smaller advective step. Supporting evidence.
- Solve by solve, on D's own path: T after the solve minus T after the same solve from the same state with E, with O, with EO, and with the explicit part alone. Records where the error first appears and which faces are cut, limited or reversed.

## Criterion
**Main cause:** removing it alone, in a valid run, leaves less than half of the peak error in BOTH cases.
- H2 by E, H3 by O, H4 by P.
- H2+H3 as a pair (gas withheld at the large step, by either limiter) only if neither passes alone and EO is valid and passes. It is then named as a pair, without shares.
- H1: the ladder cannot name it alone, because cuts also vanish at smaller steps. H1 is named only if the ladder removes more than half AND the error stays above half in a valid run at 11.25 s in which nothing is withheld. If the error goes away in such a run, the large step matters only through what is withheld.
- H5: named if refining the reference moves the peak error by more than half, or if the position shift explains more than half of it. The reference counts as converged if halving moves the peak by less than 1 %.
- Interaction: if the drop of EO differs from drop(E) + drop(O) by more than 20 % of the base error, no shares are given.
- If nothing passes: no single cause found; what is ruled out is listed.
Anything added after the results is marked as such.
