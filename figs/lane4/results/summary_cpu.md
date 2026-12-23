# Lane-4 gates, CPU arms at main 899c6d70 (driver v3 0b301025ee9ed5ecbfaa4189dbeb3a65a0b5a03401ba11510fee492b2fea9c73), 2026-12-22 17:38Z
Reruns bitwise identical (results/*_cpu_rerun.json). rho_d formed in FP64 (total_u of the FP64 departure copy).

| arm | hydro_u | scalar_s | u_p | inv N1 (uniform/pulse) | lim | inv N100 | lim | drift N1 | lim | drift N100 | lim | max dep ratio N1/N100 | min s | neg cells | upper viol | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | f64 | f64 | 1.1e-16 | 2.05e-16 / 1.65e-16 | 1.78e-15 | 4.09e-16 / 1.65e-16 | 1.78e-14 | 2.22e-16 | 7.11e-15 | 4.44e-15 | 7.11e-14 | 1 / 1 (total form) | 0.0 | 0 | 0 | ALL PASS |
| keyon32 | f32 | f64 | 1.1e-16 | 2.05e-16 / 1.65e-16 | 1.78e-15 | 4.09e-16 / 4.95e-16 | 1.78e-14 | 1.816e-9 MISS | 7.11e-15 | 8.448e-9 MISS | 7.11e-14 | 1.37e-2 / 4.45e-3 (u32x: 8.2e-10 / 2.7e-10) | -1.54e-19 MISS | 85 | 0 | gates 2,3 MISS |
| keyon32tr32 | f32 | f32 | 6.0e-8 | 4.19e-9 / 2.63e-8 | 9.54e-7 | 7.90e-8 / 1.50e-7 | 9.54e-6 | 9.27e-8 | 3.81e-6 | 1.22e-6 | 3.81e-5 | same | 0.0 | 0 | 0 | ALL PASS |

keyon32 negatives (diag_neg.py): pulse tracer only, outside its support; first at step 2 stage 0, cell (x2=3, x1=6), -1.5e-30; min -1.54e-19; 43 of 100 steps; final state min 0.0. fp32 total vs fp64 rho_d: 9.77e-8 relative.
Posted in ROUND-2 as part 1 (request r2-lane4-gates-cpu-results-20261222-1740).
