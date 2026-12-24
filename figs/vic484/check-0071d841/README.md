# #488 checks at the final head 0071d841983c70aa52d6a975c2909e2c40071575 (CUDA NETCDF=OFF tree, L40S)

`build_484l.sh` is the run script (build, gtests, package, `test_perturbation_no_cast`, `test_tracer_shortfall.py --all-float64` on CPU and CUDA, `graph_check.py` for three cases, gitlinffff's `negstart.py`, `lowinflow.py` A/B, XinyueWang05's `relay.py`, a ctest selection); per-run logs in `logs/`.

`graph_check.py`: eager vs `integration.execution: cuda-graph`, three consecutive steps with the tracer rescaled x1000 and x0.001 between steps and a rejected attempt retried at half the step inside the step; decisions compared attempt by attempt (all MATCH).
