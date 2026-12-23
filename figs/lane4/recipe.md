# Lane-4 gates (CANOE-146) recipe — second owner Sihe, 2026-12-22

Head: chengcli/snapy main 899c6d70e8f02446a47e56688a22d42b55929ae8 (= #448, R2-1 key-on tracers FP64), tree 18a16178.
Machine: one Linux box; CPU arms with the NETCDF=ON Release build (build-cpu -> aam/lane4/pkg_l4_cpu), CUDA arms with the CUDA=ON arch-89 build (build-cu -> aam/lane4/pkg_l4_cu), one L40S (GPU0).
Build script: aam/lane4/build_l4.sh (log aam/lane4/logs/build_l4.out, rc aam/lane4/build_l4.rc).

## Gates (docs/derivations/perturbation-form.md, L4.3 "Carrier, donor and inventory", at 899c6d70)
u_p = unit roundoff of the TRACER dtype: u_64 = 2^-53, u_32 = 2^-24.
(a) Inventory I_j = sum_i V_i s_ji (FP64, owned cells): |I_j(N)-I_j(0)|/I_j(0) <= 16 u_p at N=1, <= 160 u_p at N=100.
(b) Uniform-ratio drift max_i |r_i/r_0 - 1| (r = s/rho_d, FP64): <= 64 u_p at N=1, <= 640 u_p at N=100.
(c) Bounds after every RK stage: s >= 0 exactly; s <= B_i + k_p ulp_p(B_i), B_i = b rho_d,i in FP64 from the
    stored departure + working reference (block.total_u), ulp_p = upward spacing at B_i rounded to the tracer dtype;
    k_64 = 2, k_32 = 8. Worst excess in local ulps recorded before any repair.
check_redo must return 0 after every step (no floor redo).

## Deck
Base fixture: tests/test_reference_column.yaml at 899c6d70, sha256 18a84301bc14d22159b23dc5dfe043b0073fa95f61716f4c5297301d453c35d5
(dry + H2O + H2O(l), 6.4 km x 1.6 km, 32x4 cells, nghost 3, reflecting x1 / periodic x2, const gravity -9.8, rk3 cfl 0.9, implicit-scheme 0).
Edits (gates_l4.py): riemann-solver hllc (FP32 under the key admits ideal-moist + hllc only); scalar {nvar 2, names [uniform, pulse], upper-bound 2e-3}; outputs []; nlim 100.
Arms:
  keyoff64     perturbation false, reference-column removed, precision float64        deck sha256 b86d3148da84a73e61fb03fcdd36a0cd889249ab4ea52f7d39bb06e97074c600
  keyon32      perturbation true, precision float32, tracer-precision default (FP64)  deck sha256 56e52c504945061653c6ad8e9f4c528adbbc7c4d297090057d35fabb0ceb289e
  keyon32tr32  perturbation true, precision float32, tracer-precision float32          deck sha256 9e843eab7d909cffb1363b865cd0142f591929e4f5d0b95eec45808b95768576
Deck files: aam/lane4/decks/<arm>.yaml (written by gates_l4.py --deck-only).
Initial state (as tests/test_perturbation_tracer_precision.py): exner column, T = (300 + 12 z/6.4km) exner + bubble, p = 1e5 exner^(cp/rd),
  rho = p/(rd (T+bubble)), H2O mass fraction (1e-2 - 9e-3 z/6.4km)(1 + 0.3 bubble), bubble = cos^2(pi r/2) for r = sqrt(((x-800)/600)^2 + ((z-1500)/600)^2) <= 1.
Tracers: uniform r = 1e-3 everywhere; pulse r = 2e-3 * bubble (peak exactly at the bound b = 2e-3, zero elsewhere).
Steps: 100 accepted RK3 steps at the deck's max_time_step (~0.52 s).

## Driver
aam/lane4/gates_l4.py sha256 48eb8e3fccc56151125ac2ea10a663db3d4f9109e2d54d845d44cc7c511dc682
  python gates_l4.py --snapy <tree> --arm {keyoff64|keyon32|keyon32tr32} --device {cpu|cuda} --steps 100 --deckdir decks --out results/<arm>_<device>.json
Env: PYTHONPATH=<pkg>:aam/w1x/pkg_pyharp_main:aam/pert/pkg_kintera_cu274, LD_LIBRARY_PATH=.venv netcdf4.libs, DEVICE/DEVICE_ID set by the driver.
Runs: CPU keyoff64, keyon32, keyon32tr32; CUDA (L40S) keyoff64, keyon32, keyon32tr32. One GPU job at a time.
Outputs: JSON per run under aam/lane4/results, logs under aam/lane4/logs, summary table posted in ROUND-2.
Smoke (2 steps, pre-#448 package 4a15648a, CPU): keyoff64 and keyon32 run end to end; with FP32 tracers (pre-#448) keyon32 inventory moved 5e-9 and 1.1e-8 at N=2.
