# snapy #454 seat 3 (CUDA) at b495250d46ffa780a8ea830daa4243a84991971e

Tree: chengcli/snapy PR #454 head b495250d (merge of main 5c9370f0 + Jiachen's #481
test 9c8fdd38 + fix b495250d). Build: CUDA, NETCDF=ON (build-nc), one L40S; python
package pkg_r454 from that build. Main-side package for the key-off comparison:
pkg_484nc3 (tree 0071d841 = the tree of main 5c9370f0, same build recipe).

- gtest_prescribed.log: test_prescribed_after_sources.release on the CUDA build -> 14/14 PASSED,
  no SKIPPED; tracer_amounts_match_eager_on_cuda OK (204 ms), keyed_stages_are_captured_once_on_cuda OK.
- counterflow_cuda.log: tests/test_vic_counterflow.py --cuda -> rc 0 (key omitted == key false bitwise;
  key on: max |T-348 K| 2.97e-3 K over 32 steps for trace None/1e-6/1e-3 vs 1.18e-2 K key off
  after one step; filter exchange at CFL 1.2 carries the upwind water fraction).
- counterflow_cpu.log: the same on CPU plus the unittest guards (Ran 5 tests, OK).
- shortfall_cuda.log: tests/test_tracer_shortfall.py --device cuda --all-float64 -> PASS (#488 path).
- nocast.log: test_perturbation_no_cast.py -> no cross-dtype op.
- keyoff_driver.log / keyoff_moist.log (+ per-arm worker logs): key-off bitwise head vs main on CUDA:
  Straka float64, perturbation FP64, perturbation FP32 opt-in (12 steps, hydro_u/hydro_w/scalar_s/scalar_r)
  and the PR's contact deck with the key omitted (3 full 110 s steps + the 4th step that sets the
  redo flag on both sides) -> array_equal True for every field.
- ctest.log / ctest_list.txt: 23/23 passed (vic_counterflow cpu+cuda, prescribed_after_sources,
  tracer_shortfall, vic_clamp, donor_cap, vic_sphere, eb_moist, perturbation_moist, rk_stage, redo, retry).
- patch-id: 9c8fdd38 == f2da66b9 and b495250d == 388b976a (git patch-id --stable), see the review.
