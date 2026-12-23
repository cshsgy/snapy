# #480 CUDA seat: cfl 1.7 commit 448bf7d8 (tree cc8ad88b)

Commit `448bf7d8be2df901b8f21256035f50020b941154` on jihenghu `issue480-cfl17`, three commits on the reworded head `ad969003` (tree `57b84523` = `68685e3e`), no co-author lines. Not yet pushed to #480 at the time of this run.

## Diff against 68685e3e

8 files, +115/-45: `src/hydro/acoustic_filter.cpp` (10 lines: two named constants `kMaxCfl` 1.7 and `kFullStrengthCfl` 1.8, the TORCH_CHECK against 1.7 with matching error text, the strength formula reading the 1.8 constant), four test files (cfl 1.8 lines moved to 1.7; new `cfl_limit` case in `test_acoustic_coupling.py`, new `thin` case in `test_acoustic_filter_rest.py`), `tests/CMakeLists.txt` (adds `thin`), the filter guide, one command example in `docs/derivations/acoustic_cases.py`. No deck, example or CI file. `src/` diff: 35 lines, sha256 `6191329cf6ae4073`. No bypass in `src/`.

## Build

CUDA sm_89, Release, `NETCDF=OFF`, `UCX=OFF`, gcc 11.4.0, nvcc 12.8, torch 2.10.0, kintera 2.7.8; incremental build in the same tree as the `68685e3e` run; package `pkg_480_cfl17_cu`. One L40S, nothing else on the GPU.

## 1. Carry-over (filtered step unchanged)

Six-panel cubed sphere, filter on, cfl 1.5 (below both limits), FP64 key, 10 steps, `graph_count_sphere_filter.py`, compared with the saved `68685e3e` states (`hydro_u`, `scalar_s`, `hydro_u_total`, all panels):

| comparison | result |
|---|---|
| cuda-graph, 448bf7d8 vs 68685e3e | bitwise identical, max abs diff 0 |
| eager, 448bf7d8 vs 68685e3e | bitwise identical, max abs diff 0 |
| 448bf7d8, cuda-graph vs eager | bitwise identical, max abs diff 0 |

Accepted by Xi as the carry-over check: the filter-on CUDA results posted at `68685e3e` (sphere, Cartesian n48/n12, retry deck, JW06 timing, nsys profile) apply to `448bf7d8`.

## 2. Tests the cap touches (Jiheng's list), C++ (16/16) and Python (12/12)

C++ (`ctest -V`, build-cu): `test_acoustic_mesh` base, `conservation`, `seam`, `bypass_3d`, `horizontal_vic`, `mp_partition`, `mp_seam`; `test_acoustic_filter_increment` base, `mp`, `rounding`, `rounding_cuda`, `trace_cloud`, `trace_cloud_cuda`, `trace_donor`, `trace_donor_cuda`; `test_lu_failure`. All Passed.

Python (each test runs its CPU arm then its CUDA arm; `PASS cpu` and `PASS cuda` lines present):

| ctest name | result | note |
|---|---|---|
| test_acoustic_sphere_rest / pulse / coupled / vic_precision | Passed | 12 configurations each, cpu + cuda |
| test_acoustic_sphere_corner_momentum | Passed 14.8 s | cpu and cuda: CFL 1.5 RMS 0.001269 -> 0.0006364; CFL 1.7 RMS 0.001269 -> 0.0005974; no rejected step |
| test_acoustic_sphere_graph | Passed 17.4 s | 6 filtered-graph configurations incl. cfl 1.7, 18 captures / 18 graphs per run (72 with two blocks) |
| test_pert_tracer_walls | Passed | cpu + cuda |
| test_acoustic_coupling | Passed 17.3 s | `cfl_limit` (new), `diffusion_limit`, `constant_settling_limit`, `stokes_limit`, `adaptive_vic1_cfl1.7`, `adaptive_vic9_cfl1.7` and the rest, cpu + cuda |
| test_acoustic_filter_rest_rest / band / quiet | Passed 16 / 172 / 180 s | cpu + cuda |
| test_acoustic_filter_rest_thin (new) | Passed 23.5 s | cpu + cuda; with steps of cfl 1.8 length the 2-2.5 cell waves grow 9.1 % per step |

## 3. Full suites in the CUDA build

`ctest -j 4` over everything registered (1299 entries, of which 809 are vendored Eigen entries that are never run and 12 vendored BLAS entries that fail at 0 s in every build), then `ctest --rerun-failed --output-on-failure` serially.

snapy tests (`test_*`): 372 entries: after the serial rerun **355 passed, 5 skipped, 12 failed, 0 timed out** (349 passed in the parallel pass + 6 recovered serially; corrected from an earlier 360). Six of the 18 parallel-run failures were torchrun/gloo port collisions and pass serially (`x1_seam_split_mp_co4_face_density`, `output_barrier`, `cycle_diagnostics_parallel`, `parentless_cloud_nb1_mp`, `restart_cycle_limit`, `mesh_multi_block`).

The 12 remaining failures are all build-configuration, none reachable by the cfl change, and their test sources are unchanged between `68685e3e` and `448bf7d8`:

| test | cause (from the output) |
|---|---|
| test_budget, test_budget_cuda | `Output type 'budget' writes NetCDF and requires NETCDF=ON` (3 of 4 cases; the 4th skips) |
| test_straka, test_restart_multiblock, test_restart_dt_change, test_restart_output_schedule, test_restart_key_collision, test_restart_inplace_reorder, test_restart_resume_schedule, test_netcdf_axis_attrs | `netcdf output requested but this build has NETCDF=OFF: nothing is written` -> no NetCDF frames to read |
| test_rank_capture_python | `backend=ucx requested, but snapy was built without UCX support` |
| test_gloo_invalid_interface | `expected two interface errors; exit=0, matches=0`: gloo did not raise for `GLOO_SOCKET_IFNAME=snapy_no_such_interface` in this CUDA build; the same test passes in my CPU builds of main-based trees (R2-5 `b5b6ae2f`, `f82515ee`); test script and `test_output_barrier` source unchanged between the heads |

By-name rerun on the `68685e3e` package (`pkg_480_cu`, same test files): `test_rank_capture_python`, `test_restart_multiblock`, `test_netcdf_axis_attrs` fail with the identical messages (`logs/ctest_byname_68685e3e_pkg.log`). No `68685e3e` C++ binaries remain (the build directory was rebuilt in place), so the C++ entries were not rerun there; their messages are build-configuration exceptions independent of the head.

## Files

- `logs/ctest_cfl17.log` (C++ set), `logs/ctest_cfl17_py.log` (python set, full output incl. corner_momentum), `logs/ctest_full_j4.log`, `logs/ctest_full_rerun.log`, `logs/ctest_byname_68685e3e_pkg.log`, `logs/build_cu.log`
- `results/diff_src_vs_68685e3e.patch`, `results/diff_stat_vs_68685e3e.txt`, sphere json outputs
- `scripts/run_480_cfl17.sh`, `scripts/run_480_cfl17b.sh`
