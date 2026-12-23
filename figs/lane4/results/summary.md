# Lane-4 gates at main 899c6d70 (tree 18a16178): CPU and CUDA (L40S, arch 89), driver v3 0b301025ee9ed5ecbfaa4189dbeb3a65a0b5a03401ba11510fee492b2fea9c73
CPU runs 17:38Z (pkg_l4_cpu, NETCDF=ON GCC), CUDA runs 17:56Z (pkg_l4_cu, NETCDF=OFF, nvcc 12.8, CUDA_VISIBLE_DEVICES=0). Each arm run twice on each device; reruns identical except the wall_s field. Decks identical on both devices (sha256 as posted). dt identical on both devices to the printed digits.

| arm | device | inv N1 (uniform/pulse) | inv N100 | lim N1 / N100 | drift N1 | drift N100 | lim N1 / N100 | max dep ratio N1 / N100 | fp32total vs fp64 rho_d | min s | neg cells | upper viol | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | cpu  | 2.04e-16 / 1.65e-16 | 4.09e-16 / 1.65e-16 | 1.78e-15 / 1.78e-14 | 2.22e-16 | 4.44e-15 | 7.11e-15 / 7.11e-14 | 1 / 1 | 0 | 0.0 | 0 | 0 | ALL PASS |
| keyoff64 | cuda | 0 / 0 | 6.13e-16 / 0 | same | 4.44e-16 | 4.33e-15 | same | 1 / 1 | 0 | 0.0 | 0 | 0 | ALL PASS |
| keyon32 | cpu  | 2.04e-16 / 1.65e-16 | 4.09e-16 / 4.95e-16 | 1.78e-15 / 1.78e-14 | 1.816e-9 MISS | 8.448e-9 MISS | 7.11e-15 / 7.11e-14 | 1.37e-2 / 4.45e-3 | 9.77e-8 | -1.54e-19 MISS | 85 | 0 | gates 2,3 MISS |
| keyon32 | cuda | 2.04e-16 / 0 | 4.09e-16 / 4.95e-16 | same | 7.499e-10 MISS | 8.462e-9 MISS | same | 1.37e-2 / 4.45e-3 | 8.41e-8 | -1.58e-19 MISS | 208 | 0 | gates 2,3 MISS |
| keyon32tr32 | cpu  | 4.19e-9 / 2.62e-8 | 7.90e-8 / 1.50e-7 | 9.54e-7 / 9.54e-6 | 9.27e-8 | 1.22e-6 | 3.81e-6 / 3.81e-5 | same | 9.77e-8 | 0.0 | 0 | 0 | ALL PASS |
| keyon32tr32 | cuda | 3.14e-9 / 1.95e-8 | 5.76e-9 / 4.57e-7 | same | 8.34e-8 | 7.82e-7 | same | same | 8.41e-8 | 0.0 | 0 | 0 | ALL PASS |

CPU vs CUDA per gate:
- Gate 1: both devices pass every arm; the FP64-tracer arms differ at the 1e-16 level (summation order); keyon32tr32 differs within its own FP32 band (pulse N100 1.50e-7 CPU vs 4.57e-7 CUDA, limit 9.54e-6).
- Gate 2: keyoff64 and keyon32tr32 pass on both. keyon32 misses on both: N1 drift 1.816e-9 CPU vs 7.499e-10 CUDA (2.4x apart, both >1e5x the limit), N100 8.448e-9 vs 8.462e-9 (0.2% apart). The same max |rho_d'|/rho_d on both devices.
- Gate 3: keyon32 negatives on both devices, same magnitude (-1.54e-19 CPU, -1.58e-19 CUDA), more hits on CUDA (208 vs 85 cell-stage hits); upper bound never violated anywhere; the other two arms clean on both.
- rho_d_fp32total_vs_fp64_rel: 9.77e-8 CPU, 8.41e-8 CUDA (different FP32 summation of the same reference).
Part 2 posted in ROUND-2 at 1797962327.721029 (request r2-lane4-gates-cuda-results-20261222-1758).
