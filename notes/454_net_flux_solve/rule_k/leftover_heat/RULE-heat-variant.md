# Heat left by the one-pass limit: measures, variant V of rule D, cases and limits

Saved before any run of this job. Column model `two.py` SHA-256 0a79c94d14a881977339e32d9dec316e7d038893e2efcf180ade9b482aed175c (local commit 190c958f94a59355a4178cde9d67215704a320d4), closure on, one-pass limit on, no clouds, one block, x1 only, CPU, FP64.
**Seen before saving:** the bounds, cut counts and peak errors of job-434be7b2 (D 5.63 K, P 3.17 K, B 2.19 K per solve). No measured heat effect and no result of V.

## What the limit does now
`two.py`, limit(): withheld gas W_n takes the heat of its donor CELL out of the face, G' = G - sum W_n h_d,n, h_d,n = cp_n T_d + w_d^2/2. This is already the method of main (flux_positivity.cpp:104-156 at 5c9370f02d5034fec7521b1c0c0f11aec6ca56de: hspec and velocity of the donor cell). Copying main would therefore change nothing. What is left over is the gap between the heat the gas has in the FACE flux and the donor cell's.

## Variant V (rule D only)
Per gas heat in the face flux: h*_n = cp_n T* + w^2/2 with one temperature for all gases, T* = (H_f - w^2/2) / sum_n cp_n y_n,f.
H_f = G/F and y_n,f = F_n/F as the solve used them on that face (explicit flux's G_A/A and A_n/A where rule D keeps them, donor cell elsewhere). w = reconstructed upwind velocity on faces with the explicit flux's values, donor cell velocity on donor-cell faces.
**V: G' = G - sum_n W_n h*_n.** Species, total mass and momentum as now.
- Consistent in this sense: sum_n F_n h*_n = G exactly, the remaining flux is sum_n F'_n h*_n, energy stays a face flux (conserved), and on donor-cell faces V equals the present limit.
- It is a convention, not a fact of the Riemann flux: G holds only a total, and its pressure work and mixture kinetic energy are shared out by cp_n and by mass. Another split would give another V. No guard on T*; its range is reported.

## Measures (D, B, P; new cases over 0.1 K)
- **Bound**: as in rule_runs.py (b_solve_K, b_run_K). It holds only if the shares of all gases in E = G - sum F_n h_d,n have one sign. Shares are listed; mixed: no bound exists.
- **Measured, one solve**: T after the solve with the limit as it is, minus T after the same solve from the same state with the withheld gas taking h*_n. Largest over cells and solves.
- **Measured, one step**: the same difference after a whole step (three solves) begun from the same state. For B and P this is a measurement, not a variant run.
- **Measured, whole run**: D minus V, same start (D only).
- **Peak temperature error**: largest |T - T_ref| at step ends within 32 layers of the contact's exact position, and over all layers. T_ref = explicit scheme, closure on, same grid, 0.3125 s; repeated with 0.15625 s to show its own error. For g = 0 the exact field is 348 K everywhere and |T - 348| is given too. With g = -10 gas moved by the wind really cools or warms, so |T - start| of the earlier report is not an error there.

## Cases
1. The ten new cases with any rule over 0.1 K (over.txt); V on all ten, D over 0.1 K in the first four.
2. The other eight new cases in which D's limit acted (acts.txt), D and V.
3. The four layer runs (lay.txt), D and V.
4. Nine of the 51 contacts (con.txt). D's limit never acts in any of the 51 in the records, so V can only equal D there; this checks nothing else.
5. Growth, closure on, 144 starts, filter off and, if it runs in reasonable time, filter on: D and V.
First: D at em:20:110 and at mv:.95:.05:-10:40:11.25:5 must equal the saved records.

## Limits for V (1 to 6 unchanged)
1. Layer runs: peak at most 0.1 K above the worse of B and D (saved values); also given against D alone.
2. Bound below 0.1 K per solve and per run. For V the bound with one-sign shares is (largest - smallest withheld fraction) x |E|, because V hands out E by its own split and the true split is unknown. The measured leftover against h*_n is zero by construction and is NOT counted as a pass.
3. Sampled contacts: at most 1e-9 K above K's saved values. Only a sample, so not a full test.
4. Growth at most the larger of K's and 1.001, transient at most 1 % above K's (saved K records, limit on; filter off and closure on has no such K record with the limit, so D of this job is used there and said so).
5. Conservation 1e-13; no gas below -1e-14 of the density after any solve or step.
6. Per gas and sign, over- and undershoot at most 0.1 % of the initial jump above D's: at step ends, and also after every solve and stage. Both are given.
Also flagged, as in the earlier job: peak temperature error more than 0.1 K above D's on a new case.
**V helps** if it lowers D's peak error against T_ref in the four D cases; the change is given for each case whatever its sign.
Nothing is tuned after the first run.
