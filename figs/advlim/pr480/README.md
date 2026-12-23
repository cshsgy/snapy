# #480 CUDA seat (Sihe): head 6da3c4f0 vs main 8ae4aab0 on an L40S
- summary.md: the three #470 tests (head CPU + CUDA pass; main CPU + CUDA fail, CUDA in its own process), ctest (#469 increment cases incl. CUDA variants, energy conservation), filter-off bitwise head vs main on CUDA (n=12 isothermal, n=48 column; filter-on rows for information).
- scripts/: build_480.sh / build_main8a.sh (CUDA builds), run_480.sh (the chain), rest_cuda_only.py (CUDA-only wrapper for the rest test on main), filteroff_bitwise.py (rest-test mesh with the filter flag/cfl patched; --compare), band_long.py + run_480_long*.sh (long band runs, CUDA). Workspace path replaced by $WS.
- logs/: every run's log; results/bitwise.txt. The .pt states are kept locally.
