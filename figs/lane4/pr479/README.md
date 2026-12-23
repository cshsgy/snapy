# #479 CUDA seat (Sihe): chain at head caab0612e956259a4c06b834034ac55f3ebf9ddf (merge of main 29df4491), before the recapture fix

- summary.md: all tables (lane-4 test head/main, gate arms with the settled rule, key-off bitwise head vs main, block-boundary spot check, rest-and-restart, moving Straka, CUDA graph-capture counts head vs main, cubed-sphere seam counts and state).
- scripts/: graph_count_l4.py (MeshBlock.execution_report() capture counts, 20 steps), seam_state_l4.py + compare_seam.py (six-panel cubed-sphere Mesh with the FP32 key and FP64 tracers, Mesh.execution_report(), full state saved and compared per panel), rest_restart_l4.py, straka_l4.py, compare_straka.py (the #419 L4.3 checks), summarize_479.py (writes summary.md from results/), run_479.sh (the chain), run_graph_before.sh / run_graph_limon.sh / run_seam_before.sh (head counts), run_main_counts.sh (main counts). Workspace path replaced by $WS.
- results/before/: graph_before_*.json and seam_before_*.json at caab0612 on the L40S. results/main/: the same at main 29df4491 (pkg built from the main tree). results/chain/: gates (rule driver), bb (block boundary), rr (rest-and-restart), straka JSON per arm/device, compare_straka_{cuda,cpu}.txt, bb_states_bitwise.txt, seam_cmp_*_head_main.txt.
- decks/: the moist, dry and Straka decks (sha256 in each JSON).
- states/: straka_<arm>_cuda.pt (four arms), bb_keyoff64_p_nb1_{cpu,cuda}_{479,main29}.pt, bb_keyon32_{p,m}_nb2_cuda.pt, seam_before_{keyon32,keyon64}.pt (the fix-head comparison reference). CPU Straka states and the other seam arms are kept locally (size).
- logs/: chain and count logs.
Fix-head reruns (same scripts) follow in results/after/ when #479 moves.
