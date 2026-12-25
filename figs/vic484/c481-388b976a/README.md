# #481 fix on main: CUDA run of the flux-register tests

Source: main 5c9370f0 (= the squash of 0071d841) + Jiachen's two commits from
JiachenLiu-Atmos/snapy lane4/issue-481-tracer-register-v2:
test f2da66b9, fix 388b976a (local branch sihe/c481-cuda, not pushed).
Build: CUDA, NETCDF=ON (build-nc), one L40S; multi-rank not run.

- gtest_before.log: tests at f2da66b9, src at main -> 7/14 FAILED
  (keyed_tracer_wall_bookings_survive_the_hydro, keyed_tracer_wall_bookings_are_fp64,
  tracer_step_amounts_equal_the_inventory_change, tracer_stage_rates_start_from_zero_in_every_step,
  keyed_wall_bookings_on_cuda, tracer_amounts_of_a_block_step, tracer_amounts_match_eager_on_cuda)
- gtest.log / gtest_after2.log: with 388b976a -> 14/14 PASSED, including
  tracer_amounts_match_eager_on_cuda and keyed_stages_are_captured_once_on_cuda.
- shortfall_{cpu,cuda}.log: tests/test_tracer_shortfall.py --all-float64 with the fix -> PASS on both
  (the #488 tracer rejection path; the redo now also rolls back the tracer register).
- nocast.log: test_perturbation_no_cast.py with the fix -> no cross-dtype op.
- run_py.log: the marker log of the whole sequence; *.sh: the scripts.
