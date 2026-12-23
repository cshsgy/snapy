# #419 L4.3 block-boundary / flux-reversal checks at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5

Code (a) at the revert head (tree == 4a81816b). Scoring follows Jiachen's gates_l4_rule.py (JiachenLiu-Atmos/snapy lane4/gate2-rule-driver 728e28a8) on a two-block snapy.Mesh.

- bb_l4.py: the check (deck = dry rule-pass deck widened to 32x8, periodic x2, uniform wind u2 = +/-10 m/s, nb2 = 2 with the block face at x2 = 1.6 km, or nb2 = 1 as control; pulse touching the face upwind). Records the first-stage face fluxes at the block face and the periodic face, the step-1 block exchange of the pulse, gates 1-3 + the settled gate-2 rule over all owned cells, the pulse fraction in the downwind block, and the final owned state.
- run_419.sh: the 36 runs (3 arms x 2 directions x nb2 2/1 x CPU + CUDA x2), workspace path replaced by $WS. compare_419.py: nb2=2 vs nb2=1 final state, CUDA run1 vs run2, +u2 vs -u2 mirror. summarize_419.py: results/summary.md.
- results/: one JSON per run (with per-row face fluxes), compare.txt, summary.md. decks/: the driver-written decks. states/: final owned state per run (torch). logs/run_419.log: the chain log (host name removed).
- probe_mesh.py: the buffer/shape probe used while writing bb_l4.py.

Follow-up (12-23 12:2xZ): bb_l4.py now also records the elapsed model time, the distance u2*t and the step-0 pulse peak max(r)/b (extra output only). results/extra/keyon32_p_nb2_cpu_time.json is a rerun of keyon32 CPU +u2 nb2=2 with these fields; its gates, bounds and first-transfer blocks are identical to results/keyon32_p_nb2_cpu.json. Elapsed time after 100 steps 51.935 s (dt 0.5191 -> 0.5195 s), distance 519 m; max(r)/b at step 0 = 1.0000 (the pulse centre x2 = 1.0 km / z = 1.5 km is a cell centre on this grid).

Fixes after Xinyue's read (12-23 12:2xZ):
- Script versions: the 36 posted runs used bb_l4.py sha256 568396137051090b8105a4d8b3d0f3105f40f12acb57d073b578bc5d52a79d59 (bb_l4.py at commit f2435074); the file in this directory is the extended version c873d5f99ea6da56... used only for results/extra/keyon32_p_nb2_cpu_time.json. The extension adds recording fields only.
- Mirror check: compare_419.py built its tensors with torch.tensor(list), which defaults to FP32 and hid an FP64-level difference. Recomputed in FP64: keyoff64 on the L40S differs between +u2 and -u2 by 4.130e-15 relative in |pulse flux| (limit 2 u_64 = 2.22e-16, so over the limit; the donor-cell ratios still agree exactly and the donor side is correct in both directions); all other cases unchanged (CPU identical; key-on L40S 1.893e-7 within 8 u_32). compare.txt/compare.json/summary.md regenerated.
- states/*.pt are now committed (the repository's .gitignore excludes *.pt; added with git add -f).
- compare.txt (and compare.json) supersede the mirror lines in logs/run_419.log, which were printed by the FP32-cast version of compare_419.py.
