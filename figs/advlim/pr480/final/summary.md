# #480 CUDA seat, final head: 68685e3e9edd50d3a47d7afbe39ffdf3305cc4fc, tree 57b8452374e76d7cf702c712003a1864f0e1fbce (base main 26c5f0c8; fix 0a0cf53c, src identical to bfc44b7e; Zoey's three docs commits; merge of main). Results are keyed to the tree, so they carry over to the reworded head (same tree, commit messages only).

Chain: run_480_final.sh, 20:34:33Z-20:53:17Z on the L40S. Checks before building: main 26c5f0c8 is an ancestor; `git diff 26c5f0c8 68685e3e -- src/` is byte-identical to `git diff 8ae4aab0 bfc44b7e -- src/` (sha256 d41fadb0abf58fb5); compiled changes vs 386c65a3 are forward_sweep_impl.h (the fix) plus the #459 output files that came with main.

## Build (same for all my #480 CUDA packages: 6da3c4f0, 386c65a3, final head, main 8ae4aab0 and 26c5f0c8)
cmake Release, -DCUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DNETCDF=OFF -DUCX=OFF, no extra CXX/CUDA flags (compiler defaults: host gcc 11.4.0 on Ubuntu 22.04, nvcc 12.8.93), torch 2.10.0+cu128 (libtorch from the venv), kintera 2.7.8, pyharp from the main package, Python 3.12; pip package built from the tree with --no-build-isolation.

## 1. Six-panel cubed sphere, filter on (cfl 1.5, scheme 9), 10 steps (graph_count_sphere_filter.py)
| key | execution | captures | replays | eager | graphs | ms/step |
|---|---|---|---|---|---|---|
| FP64 | cuda-graph | 18 | 180 | 0 | 18 | 29.5 |
| FP64 | eager | 0 | 0 | 180 | 0 | 120.5 |
| FP32 (keyon32) | cuda-graph | 18 | 180 | 0 | 18 | 27.6 |
| FP32 (keyon32) | eager | 0 | 0 | 180 | 0 | 118.7 |
- FP64 cuda-graph vs eager: bitwise identical (all six panels, hydro_u, scalar_s, totals). FP32 key: bitwise identical.
- FP64 final vs 386c65a3 (cuda-graph): bitwise identical. FP64 final vs 6da3c4f0: round-off only, hydro_u max 3.04e-10 to 3.15e-10 (rel 1.8e-14), scalar_s <= 7.5e-15 — the same numbers 386c65a3 gave, i.e. the fix changes nothing on CUDA.
- FP32 key final vs 6da3c4f0: bitwise identical. Filter off (cfl 0.5): final vs 6da3c4f0 bitwise identical.
- hydro.icorr.fp64_fallbacks = 0 in every sphere run.
Capture counts are unchanged (18/180/18), so the column kernel's call count is unchanged and the timing was not repeated (Xi's condition).

## 2. Cartesian box (rest-test mesh via filteroff_bitwise.py, 30 steps, hydro_u after every step, CUDA)
| case | vs | result |
|---|---|---|
| n48 filter on cfl 1.5 (column solve) | 6da3c4f0 | bitwise, 30/30, final sha d01e1f1451f9 |
| n12 filter on cfl 1.5 | 6da3c4f0 | bitwise, 30/30, final sha 0031bf78ce74 |
| n48 filter off cfl 0.5 | main 26c5f0c8 (fresh run) | bitwise, 30/30, final sha d10c31055025 |
| n48 filter off cfl 0.5 | main 8ae4aab0 (saved) | bitwise |
So on this GPU the shared substitution routine rounds exactly as the rebuilt one (Jiachen's optional point 1: no difference under nvcc).

## 3. The three #470 tests at the final head: rest PASS cpu+cuda (W(200)/W(20) = 0.3068, limit 2), band PASS cpu+cuda (9.095e-11 m/s, limit 1e-9), quiet PASS cpu+cuda (9.330e-11). ctest in build-cu: 9/9 (test_acoustic_mesh_conservation = energy, test_acoustic_filter_increment, rounding + _cuda, trace_cloud + _cuda, trace_donor + _cuda, test_lu_failure).

## 4. Retry deck (Jiheng's fp64_retry_deck.py at ecda7510, unchanged) at the final head
- A, filter on, eager, plain and --split: 2,677 of 8,640 columns retried (per step 805, 753, 535, 367, 188, 26, 3, 0, 0, 0), split pairs identical to before; redo 0 on every step; execution eager 30. Compared with 6da3c4f0: 0 of 518,400 values differ, counts equal, 0 of 30 count entries changed (plain and split). Compared with 386c65a3: bitwise, counts equal.
- B, filter off cfl 0.5: eager vs strict cuda-graph at the final head: 0 of 518,400 values differ, counts equal, 0 count entries changed (graph run: captures 3, replays 30, eager 0; 3,007 of 4,320 retried). Eager and graph runs vs 6da3c4f0: bitwise, counts equal.
- C, filter on with strict cuda-graph: refused at 386c65a3 (exit 1, "acoustic-filter capture requires a local cubed sphere") and at 6da3c4f0 (exit 1: acoustic-filter capture requires a local cubed sphere).

## 5. Results at 6da3c4f0 (my earlier CUDA seat, same build settings), for the PR text
rest PASS cpu+cuda 0.3068; band PASS cpu+cuda 9.095e-11; quiet PASS cpu+cuda 9.330e-11; ctest 8/8 in build-cu: test_acoustic_mesh_conservation (energy), test_acoustic_filter_increment, rounding + _cuda, trace_cloud + _cuda, trace_donor + _cuda (test_lu_failure did not exist yet). Filter off bitwise vs main 8ae4aab0 (n48, n12); filter on differs from main from step 1 (the fix).

## Not run at the final head: timing (call counts unchanged), arm64, CPU-only compilers (Jiachen, Linfeng, Zoey cover those).
