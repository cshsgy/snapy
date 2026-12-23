# lane-4 first pass at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5 (tree 3d9211e7 == (a) 4a81816b), my v3 driver 0b301025

Build: CPU NETCDF=ON (kintera 2.7.4 pkg), CUDA sm_89 NETCDF=OFF; 100 steps; decks aam/lane4/decks (b86d3148 / 56e52c50 / 9e843eab).

Command: `python gates_l4.py --snapy <worktree> --arm <arm> --device <cpu|cuda> --steps 100 --deckdir aam/lane4/decks --out <json>` (CUDA twice).

| arm | device | gate 1 inv N1/N100 | gate 2 drift N1 | drift N100 | plain limit N100 | gate 2 pass | gate 3 neg cells / min s | bound viol | FP32 total density vs FP64 after step 100 (rel.) | all_pass |
|---|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | cpu | True/True | 2.220e-16 | 4.441e-15 | 7.11e-14 | True | 0 / 0 | 0 | 0.000e+00 | True |
| keyoff64 | cuda run1 | True/True | 4.441e-16 | 4.330e-15 | 7.11e-14 | True | 0 / 0 | 0 | 0.000e+00 | True |
| keyoff64 | cuda run2 | True/True | 4.441e-16 | 4.330e-15 | 7.11e-14 | True | 0 / 0 | 0 | 0.000e+00 | True |
| keyon32 | cpu | True/True | 1.816e-09 | 8.448e-09 | 7.11e-14 | False | 0 / 0 | 0 | 9.770e-08 | False |
| keyon32 | cuda run1 | True/True | 7.499e-10 | 8.462e-09 | 7.11e-14 | False | 0 / 0 | 0 | 8.408e-08 | False |
| keyon32 | cuda run2 | True/True | 7.499e-10 | 8.462e-09 | 7.11e-14 | False | 0 / 0 | 0 | 8.408e-08 | False |
| keyon32tr32 | cpu | True/True | 9.274e-08 | 1.218e-06 | 3.81e-05 | True | 0 / 0 | 0 | 9.770e-08 | True |
| keyon32tr32 | cuda run1 | True/True | 8.339e-08 | 7.818e-07 | 3.81e-05 | True | 0 / 0 | 0 | 8.408e-08 | True |
| keyon32tr32 | cuda run2 | True/True | 8.339e-08 | 7.818e-07 | 3.81e-05 | True | 0 / 0 | 0 | 8.408e-08 | True |

CUDA run1 == run2: gates, bounds and I0 identical for all three arms (JSON equality).
vs lane4b at 15592817 ((a)+(c)): keyoff64 and keyon32tr32 identical on CPU and CUDA; keyon32 CPU N100 8.44796e-9 vs 8.44801e-9, CUDA 8.46214e-9 both (identical).
keyon32 'FAIL' = the plain k*u_64 gate-2 limit (7.1e-14) as before; gate 3 = 0 negatives on CPU and CUDA.

Column note (12-23 11:3xZ): the "FP32 total density vs FP64" column (rho_d_fp32total_vs_fp64_rel in the JSON) is computed from the state after step 100 by the v3 driver, not at N=0; the earlier heading "N=0 offset" was a mislabel. The N=0 seeding offset of the uniform tracer is the separate number recorded by the rule driver (5.02e-10 moist, 3.38e-10 dry for keyon32).
