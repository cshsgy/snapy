# #480 factor reuse on vs off at 25cf3931 (Xi 1798123505 / 1798123979)

A separate number from the PR-text figure (38 ms = 17 %, `6da3c4f0` vs `68685e3e`, ten-step mean). Here both arms are the merged head `25cf393161ed04293b9b7a38a080fefe824c6519` (tree `b5b914e1`) built with the same flags; the OFF arm differs by one line.

## The two arms

- ON: `pkg_480_cfl15_cu`, the head as pushed (incremental build in `dev/snapy-480/build-cu`).
- OFF: `pkg_480_noreuse_cu`, a separate worktree of the same commit with `src/implicit/implicit_hydro.cpp:363` changed from `bool reuse = !retry.defined() && base.defined() && _factored;` to `bool reuse = false;` (patch `noreuse.patch`, 1 file, +1/-1; not pushed anywhere). With reuse false the second solve of each stage assembles and factors its own matrix again, as before the reuse commit; the first solve still keeps its factors (`keep` is unchanged).

Build (both arms): Release, `CUDA=ON`, `UCX=OFF`, `NETCDF=OFF`, `PNETCDF=OFF`, sm_89, nvcc 12.8.93, gcc 11.4.0, torch 2.10.0+cu128, kintera 2.7.8, driver 595.91.07, Nsight Systems 2026.3.2, one NVIDIA L40S.

Deck: JW06 Earth C48 L26 FP64, restart day 9, scheme 9, acoustic filter on, cfl 1.5, six blocks on one card (`prof/run_jw06_nvtx.py`, the profile deck). Arms alternated (ON, OFF, ON, OFF, ...).

## Card occupancy

Only runs with no other process on the card count. The script records `nvidia-smi --query-compute-apps` before and after every run (`before=[] after=[]` in `logs_run480_reuse15_cd.log`); a run with another pid at either end was redone (graph_on_r5 once, graph_off_r5 twice). Two earlier attempts whose cuda-graph and nsys phases overlapped other GPU jobs are kept under `out_shared_attempt1` / `out` but are not reported, except the eager phase of attempt 2, whose ten runs were all clean (`others=[]`).

## 1. Summed kernel time per step (nsys, 12 steps, mean of steps 3-12), two clean repeats per arm

| arm | total ms/step (repeats) | column solve `CudaColumns::columns<>` | assembly `CudaColumns::cells<13>` | everything else | launches/step |
|---|---|---|---|---|---|
| ON | 164.8 (161.9, 167.6) | 54.7 | 7.3 | 102.7 | 20,268 |
| OFF | 216.8 (221.2, 212.5) | 85.2 | 16.6 | 115.0 | 20,394 |
| OFF minus ON | **52.1 ms = 24.0 % of OFF** | +30.5 | +9.3 | +12.3 | 126 |

Where it comes from (per step, ON vs OFF): `columns<18,64>` 18 launches, 35.9-36.8 ms vs 36 launches, 75.7-81.9 ms (the second solve of each stage runs again); `columns<18,128>` (the resolve kernel) 18 launches, 11.8-12.0 ms vs none; `columns<13,128>` (redistribute) 36 launches, 6.3-6.7 vs 6.4-6.6 in both; `cells<13>` (assembly) 54 launches, 7.2-7.5 ms vs 72 launches, 16.5-16.7; `at::native::elementwise_kernel` 8,916 launches, 42-44 ms vs 8,970 launches, 51-52 ms (the elementwise work around the second assembly, Xi's "about 11 ms"); the rest of the elementwise and reduce kernels are within 1-2 ms of each other.

Spread: the two ON repeats differ by 5.7 ms, the two OFF repeats by 8.7 ms, so the saving is 52 ms with a spread of about ±7 ms. The 3 ms between the 38 and 41 ms figures of the earlier session cannot be told apart at this spread, and this measurement is not a re-measurement of those (different pair of commits, different day). Compared with the PR-text split (27 ms solve + assembly, 11 ms elementwise, 126 fewer launches), this arm pair gives 39.8 ms solve + assembly, 12.3 ms elementwise and the same 126 launches: forcing `reuse` false at this head brings the elementwise part back in full; the larger solve part is a larger `columns<18,64>` cost in this session (the ON arm's total, 164.8 ms, is itself 17 ms below the 181.9 ms measured for `68685e3e` on 12-23).

## 2. Wall time per step (ms, after the first two steps)

| mode | ON median (min-max, 5) | OFF median (min-max, 5) | saving |
|---|---|---|---|
| cuda-graph strict, 1 model day = 139 steps | 62.3 (61.0-65.6) | 69.3 (68.9-69.6) | 7.0 ms = 10.1 % of OFF; the two ranges do not overlap |
| eager, 14 steps (attempt 2, clean) | 130.9 (113.6-184.6) | 146.4 (133.6-172.7) | 15.5 ms nominal, but the ranges overlap, so no eager saving is claimed; eager is launch-bound (about 20k launches per step) |

## 3. Same answer in both arms?

Not bitwise. After 14 eager steps from the same restart: max |diff| 4.075e-10 over all blocks (hydro_u up to 2.6e-10, hydro_w up to 1.2e-10), cycle count 3690 in both, zero retries in both. Repeats of the same arm are bitwise identical (ON r1 vs r2, OFF r1 vs r2), so the difference is the reuse itself: the reused factors come from the first solve's matrix, which differs from the re-assembled one by round-off (the same effect seen on the sphere between `68685e3e` and `6da3c4f0`, 3.0e-10). Full listing: `R480T_CMP*` lines in `logs_run480_reuse15_timing.log`.

## Files

`noreuse.patch`; `analysis_cd.txt` (clean cuda-graph + nsys, with the per-kernel tables); `analysis.txt` (attempt 2: its eager block is the clean eager data; its graph/nsys blocks are shared-card and not used); `logs_run480_reuse15_cd.log` (occupancy before/after every run) and `logs_run480_reuse15_timing.log`; `out_cd/*/steps.csv` and `out/eager_*/steps.csv` per-step wall logs; `out_cd/stats_*.csv` nsys exports; scripts `run_480_noreuse_build.sh`, `run_480_reuse15_timing.sh`, `run_480_reuse15_cd.sh`, `analyze_reuse15.py`. The `.nsys-rep` and `.sqlite` files (16-46 MB each) stay on the host. Paths sanitised (`$WS`, `$HOME`).
