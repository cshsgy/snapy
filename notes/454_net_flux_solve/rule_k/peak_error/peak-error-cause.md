# What causes rule D's 8.5 K and 11.0 K peak temperature errors

Column model of design A (`two.py` of local commit 190c958f94a59355a4178cde9d67215704a320d4, on pushed head a3a8ee4b5c612a94611080d1b3bfb947db5dcbcc), closure on, CPU, FP64, 384 layers of 500 m. Installed diagnostic snapy build; not a snapy build of A.
Plan and criterion saved before the first diagnostic run: SHA-256 08e2b6544733cb073589d97b92fc042272d5aadcded96284b7aecfe3fc83d3d2, 2026-12-26T07:42:22Z. Addendum for the density term, written after those results and before its own runs: 7b6a37035ab337e7c299b28d4844a2aea22f4419c1c940b2897a67931ccb17f2, 07:44:26Z.

## Result
**Main cause, by the saved criterion: the large-step error of the implicit net-flux solve (H1).** It is shared by D, P and B.
- It is there with nothing withheld. With both limiters undone the runs stay valid and the error is 12.7 and 12.2 K, not lower.
- Halving the step leaves 3.4 and 3.2 K.
- It starts in the first solve. Without gravity the explicit part alone keeps 348 K exactly; the net-flux solve then makes 8.6 K in layer 193. That solve has no limiter cut, no reversed face, and the one-pass limit takes 0.2 % of one layer's mass (1.2 % in G10); without it that solve makes 8.9 K (9.1 K in G10).

**Largest part found inside the solve (added after the results): the density term.** The solve lets the mass flux follow the donor layer's end-of-solve density, while face composition and heat per mass stay at their old values. Without this term the first solve makes 0.03 K instead of 8.6 K, and the peak errors fall to 4.5 and 4.2 K.
**Taken alone it just misses the bar in one case:** 53 % is left at 8.5 K (under 50 % needed), 38 % at 11.0 K. With the one-pass limit off as well, 19 % is left in both. That pair was not in the saved plan.
The changes do not add up, so no shares are given: switching the one-pass limit off changes the error by +16 % and -12 % with the term in, and more than halves it with the term out.

## Peak error, K
Largest |T - T_ref| at the five step ends within 32 layers of the contact. G10: `mv:.95:.05:-10:40:11.25:5`; G0: `mv:.95:.05:0:40:11.25:5` (no gravity). Water 0.95 below, 0.05 above, 348 K, 40 m/s upward, 11.25 s: 0.9 layer per step.

| run | G10 | G0 | less than half left in both? |
|---|---|---|---|
| D as recorded | 8.52 | 10.98 | - |
| H2: explicit limiter's cuts undone | 10.48 | 8.56 | no |
| H3: one-pass limit off | 9.87 | 9.65 | no |
| both | 12.67 | 12.20 | no |
| H4: rule P (reconstructed values on reversed and near-zero faces) | 9.65 | 8.71 | no |
| rule B | 16.29 | 16.88 | no |
| H1: step / 2 (nothing withheld) | 3.44 | 3.24 | yes |
| step / 3 | 1.35 | 1.78 | yes |
| step / 4, 6, 9 | 1.27, 1.15, 1.02 | 1.69, 1.55, 1.40 | yes |
| step / 12, 18, 36 | 0.93, 0.78, 0.51 | 1.28, 1.09, 0.72 | yes |
| donor-cell reconstruction, own reference | 11.18 | 13.46 | no |
| *added:* density term off (N) | 4.49 | 4.18 | **no: 53 %, 38 %** |
| *added:* N, cuts undone | 2.52 | 2.90 | yes, two changes |
| *added:* N, one-pass limit off | 1.60 | 2.06 | yes, two changes |
| *added:* N, donor-cell reconstruction (nothing withheld) | 1.34 | 1.78 | yes, two changes |
| *added:* P with N | 4.49 | 4.18 | yes, 47 and 48 % of P's own |
| *added:* B with N | 7.38 | 7.46 | yes, 45 and 44 % of B's own |

From step / 3 on, and in the last N runs, the peak lies at or near the window's edge, far from the contact; its origin was not examined. Within 8 layers of the contact the ladder gives 8.52, 3.44, 0.82, 0.64, 0.45, 0.28, 0.18, 0.09, 0.05 K (G10) and 10.98, 3.24, 1.09, 0.90, 0.64, 0.39, 0.25, 0.11, 0.04 K (G0).

Wind at the same 11.25 s step (same acoustic step, contact crosses less of a layer), D:

| wind, m/s | 10 | 20 | 30 | 40 |
|---|---|---|---|---|
| G10 / G0, K | 0.80 / 0.58 | 3.34 / 3.19 | 6.83 / 6.51 | 8.52 / 10.98 |
| with N | - | 0.79 / 1.01 | - | 4.49 / 4.18 |

So the error follows how much of a layer the contact crosses in a step, not the acoustic step alone.

## Validity
All D runs above are valid (no negative gas, conservation better than 1e-13). Not counted: P and B with the one-pass limit off, and B with both off (gas down to -0.4 % of the density).

## Hypotheses
| | outcome |
|---|---|
| H1 large implicit step | **met.** Ladder more than halves the error, and it stays at 12.7 / 12.2 K at the full step with nothing withheld |
| H2 explicit limiter's cuts | not the cause. First cut is in the third solve, after the error. Undoing them raises G10 and lowers G0 by 22 % |
| H3 gas withheld by the one-pass limit | not the cause alone. It is the largest part found of what is left once the density term is out |
| H4 donor-cell values on reversed faces | not the cause. First reversed face is in the second solve, after the error. P raises G10 by 1.1 K and lowers G0 by 2.3 K |
| H5 reference | ruled out. Halving its step twice moves T by at most 0.0009 K. Its error in G0, where T is exactly 348 K, is 0.0003 K. Its result has the same bits with snapy's limiter off, so nothing is cut in it. Allowing a 2-layer position shift leaves 8.51 and 10.98 K |

First two solves, G0 (largest |T - 348| near the contact):

| | start | explicit part alone | full solve | full solve without the density term, own path |
|---|---|---|---|---|
| step 1, solve 1 | 0 | 0.00 | 8.63, layer 193 | 0.03 |
| step 1, solve 2 | 8.63 | (not meaningful from a disturbed state) | 35.2, layer 193 | 1.15 |

These are values inside a step, before the Runge-Kutta average. The recorded peak is at the end of step 2, layer 195, in both cases. There cuts, limit and reversed faces are all active, but the error at the end of step 1 is already 7.8 and 6.9 K.

## Why (reading of the code, not separately tested)
In `Mesh2.solve`, the mass flux is A + h rho_f du + A d(rho_d)/rho_d. The last term (`S0`) uses the new donor density. A 0.95/0.05 water contact crossing 0.9 of a layer changes that density by a large factor in one solve. With old composition and heat per mass, the flux no longer carries the matching volume of gas, the pressure is disturbed and compression changes T.

## What it bears on
- **F6** (heat left by the one-pass limit): not the cause of these errors, and its measured size does not change. The amount the limit withholds, and so that heat, does depend on the path set by the solve.
- **D as provisional choice:** no reason to prefer P or B, which share the cause; B is worse here. It is a limitation of design A's solve that the text on D should state: sharp, strong composition contacts crossing much of a layer in one step.

## Checks
D, P, B and the reference (its 0.3125 and 0.15625 s runs) equal the saved records bit for bit. Undoing the cuts by hand and switching the limiter off in the build agree: 10.483 and 10.486 K (G10), 8.562 and 8.562 K (G0).

## Not covered
Stability, growth and accuracy elsewhere with the density term off (it is a diagnostic, not a proposal); other contrasts, downward wind, finer grid (the reference is on the same grid); the second limit's mechanism; the remaining 1.6 and 2.1 K; clouds, methane, horizontal filter, several blocks, CUDA, a snapy build of A.
