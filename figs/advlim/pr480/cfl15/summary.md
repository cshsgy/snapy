# #480 CUDA seat: pushed head 25cf3931 (cfl 1.5 version, tree b5b914e1)

Head `25cf393161ed04293b9b7a38a080fefe824c6519`, tree `b5b914e17df5debbe9ff593dcbf5bc488b7aac00`, on base `26c5f0c8` (read from `refs/pull/480/head` at 14:43 UTC, 2026-12-24). Co-author lines in the commit messages: 0.

## Diffs

- Against `68685e3e` (the previous head): `src/` is one file, `src/hydro/acoustic_filter.cpp` +10/-3: the TORCH_CHECK limit becomes the named constant `kMaxCfl = 1.5` with the matching error text (the error text mentions the aspect ratio 1.25; there is no check on the aspect), and `kFullStrengthCfl = 1.8` keeps the strength formula as before. Whole diff 8 files +184/-46 (two docs files, `tests/CMakeLists.txt`, four tests).
- Against `448bf7d8` (the cfl 1.7 commit I ran on 12-23): `src/` + `tests/` differ in 5 files, +24/-20 (`acoustic_filter.cpp`, `test_acoustic_coupling.py`, `test_acoustic_filter_rest.py`, `test_acoustic_mesh.cpp`, `test_acoustic_sphere.py`); the limit and the test cases move from 1.7 to 1.5.
- Patches and stat files are in `results/`.

## Build

Incremental CUDA build of the same tree as the `68685e3e` and `448bf7d8` runs (`build-cu`): Release, `CUDA=ON`, `UCX=OFF`, `NETCDF=OFF`, `PNETCDF=OFF`, sm_89, nvcc 12.8.93, gcc 11.4.0, torch 2.10.0+cu128, kintera 2.7.8, driver 595.91.07, one NVIDIA L40S. Package `pkg_480_cfl15_cu` imports the rebuilt library. Build 14:43:27 to 14:46:11 UTC.

The card was shared with an unrelated job during this run, so no timing is claimed here; every check is a pass/fail or a bitwise comparison.

## 1. Carry-over: the filtered step is unchanged

Six-panel cubed sphere, acoustic filter on, cfl 1.5, FP64 key (`keyon64`), 10 steps, `graph_count_sphere_filter.py`, states (`hydro_u`, `scalar_s`, totals) compared with the saved `68685e3e` states (`states/final`):

| comparison | result |
|---|---|
| cuda-graph, 25cf3931 vs 68685e3e | bitwise identical, max abs diff 0 |
| eager, 25cf3931 vs 68685e3e | bitwise identical, max abs diff 0 |
| 25cf3931, cuda-graph vs eager | bitwise identical, max abs diff 0 |

cuda-graph run: 18 captures, 180 replays, 18 graphs, 0 eager stages, no negative or NaN cells. Eager run: 0 captures, 180 eager stages. So the filter-on CUDA results posted at `68685e3e` (sphere, Cartesian n48/n12, retry deck, JW06 timing, nsys profile) carry over to this head, as they did to `448bf7d8`.

## 2. ctest set in build-cu: 28/28 passed (628 s)

`ctest -R 'test_acoustic_mesh|test_lu_failure|test_acoustic_coupling|test_pert_tracer_walls|test_acoustic_sphere_|test_acoustic_filter_rest_|test_acoustic_filter_increment' -V`, package on `PYTHONPATH`.

C++ (16/16): `test_acoustic_mesh` base, `conservation`, `seam`, `bypass_3d`, `horizontal_vic`, `mp_partition`, `mp_seam`; `test_acoustic_filter_increment` base, `mp`, `rounding`, `rounding_cuda`, `trace_cloud`, `trace_cloud_cuda`, `trace_donor`, `trace_donor_cuda`; `test_lu_failure`.

Python (12/12; each test runs its CPU arm then its CUDA arm, `PASS cpu` and `PASS cuda` lines present in the log):

| ctest name | result | note |
|---|---|---|
| test_acoustic_sphere_rest / pulse | Passed 12.5 / 20.4 s | 12 configurations each on cpu and on cuda |
| test_acoustic_sphere_coupled / vic_precision | Passed 6.7 / 5.5 s | cpu + cuda |
| test_acoustic_sphere_corner_momentum | Passed 12.3 s | cpu and cuda: C24, CFL 1.5, corner momentum RMS 0.001269 -> 0.0005981, no rejected step |
| test_acoustic_sphere_graph | Passed 19.7 s | 6 filtered-graph configurations (hllc/lmars, VIC 0/1/9, float32/float64, one and two blocks): 18 captures / 18 graphs / 0 eager per run, 72 with two blocks |
| test_pert_tracer_walls | Passed 3.6 s | cpu + cuda |
| test_acoustic_coupling | Passed 17.9 s | 15 cases on cpu and 15 on cuda: `cfl_limit` (now the 1.5 limit), `diffusion_limit`, `constant_settling_limit`, `stokes_limit`, `tracer_transfer`, `partial_vic`, `diffusion`, `sedimentation`, `coupled_stage`, `wide_vic`, `bypass_2d`, `adaptive_vic1_cfl1.2`, `adaptive_vic1_cfl1.5`, `adaptive_vic9_cfl1.2`, `adaptive_vic9_cfl1.5` |
| test_acoustic_filter_rest_rest / band / quiet | Passed 21 / 208 / 213 s | cpu + cuda; band 2-2.5 cells 0.183 % per step over 192-300 |
| test_acoustic_filter_rest_thin | Passed 36.4 s | cpu + cuda; the box case now runs at cfl 1.5 (was 1.7 at 448bf7d8); the test's own diagnostic line says that with steps of cfl 1.8 length the 2-2.5 cell waves grow 18.2 % per step (9.1 % printed by the 448bf7d8 version of the test, whose column was different) |

## Not run at this head

Timing of any kind (card shared); the full C++ and Python suites (last run on `448bf7d8`, 355 passed); the arm64 set (Jiachen); CPU-only builds (Zoey, Linfeng). The factor-reuse on/off timing Xi asked for is a separate item and will be posted separately.

## Files

`logs/`: `build_cu.log`, `pkg_cu.log`, `sph64_on_graph.log`, `sph64_on_eager.log`, `ctest_cfl15.log` (ctest -V). `results/`: diff stats and patches, the two sphere json files. `scripts/`: `run_480_cfl15.sh`, `graph_count_sphere_filter.py`. Paths are sanitised (`$WS` = my workspace, `$HOME`).
