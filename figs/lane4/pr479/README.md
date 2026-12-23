# #479 CUDA seat (Sihe): scripts and before-fix records at caab0612e956259a4c06b834034ac55f3ebf9ddf

- scripts/graph_count_l4.py: CUDA stage-graph capture count (MeshBlock.execution_report()) on the dry ideal-moist/HLLC Straka or the lane-4 gate deck, 20 steps, ms/step.
- scripts/seam_state_l4.py: six-panel cubed-sphere Mesh (tests/test_cubed_sphere_capture.py deck) with the FP32 key and FP64 tracers; execution_report() per step and the full six-panel state saved for bitwise comparison (scripts/compare_seam.py).
- scripts/rest_restart_l4.py, straka_l4.py, compare_straka.py: the #419 L4.3 rest-and-restart and moving-Straka checks; run_479.sh: the full chain (workspace path replaced by $WS).
- results/before/: graph_before_*.json (single block, L40S) and seam_before_*.json (cubed sphere, L40S) at caab0612, before any recapture fix.
Full results, states and the summary follow when the chain and the fix-head reruns are done.
