# #480 CUDA seat, part 2: the reuse head 386c65a37b5614f5a148531ba709af950930e415 (tree 0f413064; = d6b96c86 minus a docs-only commit) vs 6da3c4f0 and main 8ae4aab0, L40S, CUDA sm_89 builds (NETCDF=OFF), kintera 2.7.8

Chains: run_480_reuse.sh (logs_run480_reuse.log, 18:31:38Z-18:48:28Z; build 18:31-18:41Z), run_480_reuse2.sh (keyon32 sphere, 18:48:30Z-18:48:47Z), run_480_timing.sh (18:50:17Z-18:52:01Z), run_480_timing3.sh (three-way, 18:54:08Z-18:56:38Z). The diff vs 6da3c4f0 (results/diff_vs_6da3c4f0.patch, 6 files +318/-29) touches src/implicit only (forward_sweep_impl.h, implicit_dispatch.hpp, implicit_hydro.cpp/.hpp, vic_kernels.h) plus tests/test_lu_failure.cpp; the reuse (VicStage::resolve on the kept factors) is dispatched by device, so it runs on CUDA too.

## 1. Six-panel cubed sphere, filter on (cfl 1.5, scheme 9), 10 steps, FP64 key on (graph_count_sphere_filter.py; the bar settled with Xi: 18 captures / 180 replays / 18 graphs)

| build | execution | captures | replays | eager stages | graphs | ms/step |
|---|---|---|---|---|---|---|
| reuse 386c65a3 | cuda-graph | 18 | 180 | 0 | 18 | 29.24 |
| reuse 386c65a3 | eager | 0 | 0 | 180 | 0 | 116.79 |
| 6da3c4f0 (earlier run) | cuda-graph | 18 | 180 | 0 | 18 | (same bar) |

- reuse: cuda-graph vs eager, filter on: bitwise identical on all six panels (hydro_u, scalar_s).
- reuse vs 6da3c4f0, cuda-graph, filter on: round-off only, hydro_u max abs 3.0-3.2e-10 (rel 1.8e-14), scalar_s <= 7.5e-15 (the reused substitution orders the arithmetic differently from a rebuilt one; the PR's test asserts bit equality per solve on x86 Linux and that holds on CUDA here in ctest, see section 5; the state drift over 10 steps is the summed round-off of the Woodbury solves, FP64 key).
- reuse vs 6da3c4f0, filter off (cfl 0.5): bitwise identical.
- FP32 key (keyon32, run_480_reuse2.sh): reuse graph vs eager bitwise; 6da3c4f0 graph vs eager bitwise; reuse vs 6da3c4f0 bitwise identical (the FP32 column solve is Cartesian-only, so the sphere's solves are FP64 and the kept factors reproduce the rebuild bit for bit).
- FP64 retry columns (hydro.icorr.fp64_fallbacks) read after every run: 0 in all seven sphere runs. A captured filtered stage with an FP64 retry cannot occur: the filter stage is captured only on the local cubed sphere, and the FP32 solve exists only on Cartesian grids. The forced-retry graph-vs-eager run was therefore dropped (Xi 1798051453, Jiheng 1798051644); the replacement check, 386c65a3 vs 6da3c4f0 on CUDA on a Cartesian FP32 deck with a nonzero retry count, waits for Jiheng's deck.

## 2. Cartesian box (the rest test's mesh via filteroff_bitwise.py, 30 steps, hydro_u after every step, CUDA)

| case | reuse vs | result |
|---|---|---|
| n48 filter on cfl 1.5 (column solve) | 6da3c4f0 | bitwise identical, 30/30 steps, dt identical, final sha d01e1f1451f9 |
| n12 filter on cfl 1.5 | 6da3c4f0 | bitwise identical, 30/30, final sha 0031bf78ce74 |
| n48 filter off cfl 0.5 | main 8ae4aab0 | bitwise identical, 30/30, final sha d10c31055025 |

So on the Cartesian grid the reused second solve reproduces the rebuilt one bit for bit on this GPU (nvcc 12.8, sm_89); the arm64 difference Jiachen sees is compiler fusing (Jiachen 1798051500), not present here.

## 3. The three #470 tests at the reuse head (tests/test_acoustic_filter_rest.py): rest PASS cpu + cuda (0.3068), band PASS cpu + cuda (9.095e-11), quiet PASS cpu + cuda (9.330e-11); identical numbers to 6da3c4f0.

## 4. ctest in build-cu: 9/9 passed (test_acoustic_mesh_conservation, the increment cases incl. the CUDA variants, and the new test_lu_failure with second_solve_on_kept_factors_equals_a_rebuild on CPU and CUDA).

## 5. Timing: JW06 C48 FP64 scheme 9, filter cfl 1.5, restart state_d09, one model day = 139 steps, GPU alone, start-up/output excluded (results/timing_table.txt)

| build | s/day median (range) | ms/step median | ratio to main |
|---|---|---|---|
| main 8ae4aab0 | 11.94 (11.94-12.15) | 85.9 | 1 |
| 6da3c4f0 (exchange rebuilt) | 14.18 (14.11-14.21) | 102.0 | 1.16-1.19 |
| reuse 386c65a3 | 14.13 (13.72-14.27) | 101.6 | 1.13-1.20 |

Paired reuse-vs-rebuilt savings (same repeat index): session A (base/reuse pairs) +0.2 %, -1.4 %, -0.1 %; session B (main/base/reuse triples) -0.6 %, +0.6 %, +2.7 %. Median of the six: +0.05 %. The run-to-run spread of one build is +-1.5 %, so the reuse gives no measurable saving on the L40S at this deck: the second solve's GPU cost is not in the factorisation (my earlier profile at f3d72299 showed the fused solve-columns kernel doubling with the rebuilt exchange: 32 -> 68 ms per step, and the reuse still runs that kernel once more as a resolve). The CPU gain Jiheng measured (214.8 -> 198.4 ms per filtered step) is not contradicted; it just does not carry to the GPU.

Earlier numbers (results.txt, 12-23 morning, kintera 2.7.4 env, e42170d7 fix): main 14.5 s/day, fix 17.6, ratio 1.21; today's absolute numbers are lower in this environment but the fix/main ratio is the same within the spread.

## 6. Still open for this seat
- Jiheng's Cartesian FP32 deck with a nonzero FP64 retry count: run 386c65a3 vs 6da3c4f0 on CUDA, report retry counts and the comparison.
- The arm64 FMA fix (shared substitution code) once pushed: rerun the Cartesian bitwise, sphere graph/eager, rest/band/quiet, ctest and a timing pair at the new head.
- Review only after the merge holds lift and CI is green at the final head.
