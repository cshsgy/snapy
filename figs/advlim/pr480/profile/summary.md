# #480 nsys profile of one filtered JW06 C48 step (Xi 1798053536/1798053611): 6da3c4f0 (exchange rebuilt) vs the final head 68685e3e (tree 57b84523, factors reused)

Deck and settings as the timing runs: JW06 Earth C48 L26 FP64, restart day 9, scheme 9, acoustic filter on at cfl 1.5, six blocks on one L40S. The timing runs were EAGER (the trial driver sets integration/execution eager), so the profiled runs are eager too; nsys was started with --cuda-graph-trace=node anyway (no graphs occur). Driver: run_jw06_nvtx.py = a copy of aam/jw06trial/run_jw06_trial.py with one NVTX range per RK stage ("step<cycle>/stage<k>"); 12 steps profiled, the 10th (cycle 3686) analysed. Kernel attribution: nsys sqlite export, CUPTI runtime launch records whose start lies inside a stage's NVTX range (launches come from the Mesh's block worker threads, and the stages are sequential with host syncs), joined to the kernel records by correlationId (analyze_sqlite.py). nsys 2026.3.2, nvcc 12.8.93, torch 2.10.0+cu128, kintera 2.7.8.

## 1. Summed GPU kernel time per stage, step 10 (ms; sums over the six block streams, which overlap, so they exceed the wall time)
| head | stage0 | stage1 | stage2 | step | kernels launched |
|---|---|---|---|---|---|
| 6da3c4f0 | 72.73 | 73.23 | 73.06 | 219.0 | 20,394 |
| final 68685e3e | 60.56 | 55.69 | 61.79 | 178.0 | 20,268 |

## 2. Kernels, ms per step (launches), 6da3c4f0 vs final; the column-solve kernels are snap's CudaColumns::columns<N,threads> instantiations of vic_stage_run
kernel | 6da3c4f0 ms per step (launches) | final ms per step (launches) | diff
snap::CudaColumns/vic_stage_run/VicLayout/VicParams<17,64> | 78.374 (36) | 0.000 (0) | -78.374
elementwise_kernel | 24.393 (4176) | 21.548 (4176) | -2.846
snap::CudaColumns/vic_stage_run/VicLayout/VicParams<18,64> | 0.000 (0) | 42.497 (18) | +42.497
vectorized_elementwise_kernel | 18.422 (5178) | 18.747 (5124) | +0.324
vectorized_elementwise_kernel/add | 15.960 (3420) | 14.719 (3420) | -1.241
snap::CudaColumns/vic_stage_run/VicLayout/VicParams | 17.722 (72) | 7.496 (54) | -10.227
elementwise_kernel/add | 10.899 (1494) | 6.455 (1440) | -4.444
snap::CudaColumns/vic_stage_run/VicLayout/VicParams<18,128> | 0.000 (0) | 13.993 (18) | +13.993
snap::CudaColumns/vic_stage_run/VicLayout/VicParams<13,128> | 6.735 (36) | 6.945 (36) | +0.210
snap::hydro_ref_x | 5.708 (18) | 5.719 (18) | +0.011
snap::reconstruct_cells/ReconstructCell/Scheme | 5.080 (126) | 5.283 (126) | +0.203
elementwise_kernel/copy_ | 4.752 (1824) | 4.666 (1824) | -0.086
reduce_kernel/MaxNanFunctor | 4.312 (72) | 4.254 (72) | -0.058
reduce_kernel/sum_functor | 3.868 (234) | 3.710 (234) | -0.159
snap::native/riemann_cuda_loop/RiemannKind/RiemannParams | 3.423 (54) | 3.233 (54) | -0.190
elementwise_kernel/fill | 3.348 (576) | 3.128 (576) | -0.220
_scatter_gather_elementwise_kernel/gather | 2.146 (342) | 2.094 (342) | -0.052
snap::native/call_cs_matrix_vec_cuda | 1.806 (360) | 2.176 (360) | +0.370
snap::native/call_coord_vec_raise_cuda | 2.295 (108) | 1.443 (108) | -0.851
elementwise_kernel/where | 1.425 (252) | 1.477 (252) | +0.052
snap::AcousticFilter | 1.133 (90) | 1.189 (90) | +0.055
vectorized_elementwise_kernel/sqrt | 0.972 (216) | 0.957 (216) | -0.015
index_elementwise_kernel/index | 0.939 (324) | 0.968 (324) | +0.030
reduce_kernel | 0.822 (180) | 0.821 (180) | -0.001
unrolled_elementwise_kernel/copy_ | 0.718 (252) | 0.674 (252) | -0.043
/index | 0.629 (72) | 0.566 (72) | -0.064
elementwise_kernel/div | 0.481 (18) | 0.518 (18) | +0.038
unrolled_elementwise_kernel/add | 0.469 (216) | 0.369 (216) | -0.100
tensor_kernel_scan_innermost_dim | 0.230 (36) | 0.446 (36) | +0.215
index_elementwise_kernel/copy_ | 0.288 (72) | 0.300 (72) | +0.012

launch-count differences:
  snap::CudaColumns/vic_stage_run/VicLayout/VicParams<17,64>: 36 -> 0 launches, 78.374 -> 0.000 ms
  snap::CudaColumns/vic_stage_run/VicLayout/VicParams<18,64>: 0 -> 18 launches, 0.000 -> 42.497 ms
  vectorized_elementwise_kernel: 5178 -> 5124 launches, 18.422 -> 18.747 ms
  snap::CudaColumns/vic_stage_run/VicLayout/VicParams: 72 -> 54 launches, 17.722 -> 7.496 ms
  elementwise_kernel/add: 1494 -> 1440 launches, 10.899 -> 6.455 ms
  snap::CudaColumns/vic_stage_run/VicLayout/VicParams<18,128>: 0 -> 18 launches, 0.000 -> 13.993 ms

Reading: at 6da3c4f0 each stage runs the column solve twice per block (columns<17,64>: 36 launches per step, 78.4 ms) and the assembly twice (the untemplated VicParams line: 72 launches, 17.7 ms). At the final head the first solve keeps its factors (columns<18,64>: 18 launches, 42.5 ms, the wider layout holds the pivots) and the second pass is the resolve kernel (columns<18,128>: 18 launches, 14.0 ms) with one assembly (54 launches, 7.5 ms). So the second pass costs about 14 ms of kernel time instead of about 48 ms (half of 78.4 plus half of 17.7): 41 ms of summed kernel time per step are gone (-19 %). Everything outside the column solve is within +-5 ms between the heads.

## 3. Wall time per step (no nsys)
| mode | 6da3c4f0 | final | note |
|---|---|---|---|
| eager, 14-step runs, mean of steps 4-14 | 97.3 ms | 98.2 ms | matches the earlier 3-pair timing (102.0 / 101.6 ms) |
| eager, launches per step | 20,394 | 20,268 | about 4.8 us of wall per launch: the eager step is launch-bound, so kernel time saved does not reach the wall |
| strict cuda-graph, 139 steps (1 model day), 5 alternating pairs, ms/step | 78.4 74.6 76.5 73.7 73.3 (median 74.6) | 75.3 67.1 69.5 65.5 67.3 (median 67.3) | paired saving +4.0 +10.0 +9.2 +11.2 +8.2 %, median +9.2 % |

Under cuda-graph the launch cost is gone and the reuse shows: about 9 % per filtered step on this deck. Under eager it shows nothing, which is what the earlier timing measured. (Graph execution alone takes this deck from 98 to 75 ms per step at 6da3c4f0.)

## 4. FP32 key (single timings)
The JW06 deck refuses dynamics.perturbation ("needs a reference column"), so the FP32 key cannot be timed on it. Single 10-step cuda-graph timings of the six-panel sphere deck of graph_count_sphere_filter.py with the FP32 key (keyon32, filter on): 6da3c4f0 27.38 ms/step, 386c65a3 27.40, final 27.64; with the FP64 key: 29.49 / 29.24 / 29.51. One run each, no spread estimate.

## Files
prof_480.sh (profile chain), graph_timing.sh + graph_timing2.sh (cuda-graph timing), run_jw06_nvtx.py (driver copy), analyze_sqlite.py, profile_tables.txt, graph_timing_table.txt, out/stats_<head>_*.csv (nsys stats), logs/. The .nsys-rep and .sqlite files (16 MB each) are kept locally.

## 5. Step-to-step variation (Xi 1798060113): every one of the 12 profiled steps is listed in steps_table.txt; the means below use the 10 steps after warm-up (steps 3 to 12). Summed kernel ms per step split into the column-solve/assembly kernels (snap::CudaColumns instantiations) and everything else (analyze_steps.py)
| | 6da3c4f0 mean of steps 3-12 (sd) | final mean of steps 3-12 (sd) | drop |
|---|---|---|---|
| total | 219.9 (2.0) | 181.9 (3.9) | 38.0 |
| column solve + assembly | 101.1 (1.8) | 74.2 (3.1) | 26.9 |
| everything else | 118.7 (2.3) | 107.7 (1.2) | 11.0 |
The "everything else" drop is present in every one of the 12 listed steps (7 to 15 ms, never positive), so it is not step-to-step variation: it is the elementwise work around the removed second assembly (54 fewer launches per step: elementwise add 1494 -> 1440, vectorized elementwise 5178 -> 5124, each a few ms). Step 10 alone (the table in section 2) sits within the spread: total -41.0, solve/assembly -31.9, rest -9.1. For the PR text: about 27 ms of the drop is the column solve and assembly, about 11 ms the surrounding elementwise kernels, 38 ms (17 %) in total per filtered step, summed over the six block streams; launches per step drop by 126 = 54 + 54 elementwise + 18 assembly.
