# #419 L4.3 block-boundary / flux-reversal checks at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5

Code (a) at the revert head (tree == 4a81816b). Scoring follows Jiachen's gates_l4_rule.py (JiachenLiu-Atmos/snapy lane4/gate2-rule-driver 728e28a8) on a two-block snapy.Mesh.

- bb_l4.py: the check (deck = dry rule-pass deck widened to 32x8, periodic x2, uniform wind u2 = +/-10 m/s, nb2 = 2 with the block face at x2 = 1.6 km, or nb2 = 1 as control; pulse touching the face upwind). Records the first-stage face fluxes at the block face and the periodic face, the step-1 block exchange of the pulse, gates 1-3 + the settled gate-2 rule over all owned cells, the pulse fraction in the downwind block, and the final owned state.
- run_419.sh: the 36 runs (3 arms x 2 directions x nb2 2/1 x CPU + CUDA x2), workspace path replaced by $WS. compare_419.py: nb2=2 vs nb2=1 final state, CUDA run1 vs run2, +u2 vs -u2 mirror. summarize_419.py: results/summary.md.
- results/: one JSON per run (with per-row face fluxes), compare.txt, summary.md. decks/: the driver-written decks. states/: final owned state per run (torch). logs/run_419.log: the chain log (host name removed).
- probe_mesh.py: the buffer/shape probe used while writing bb_l4.py.

Follow-up (12-23 12:2xZ): bb_l4.py now also records the elapsed model time, the distance u2*t and the step-0 pulse peak max(r)/b (extra output only). results/extra/keyon32_p_nb2_cpu_time.json is a rerun of keyon32 CPU +u2 nb2=2 with these fields; its gates, bounds and first-transfer blocks are identical to results/keyon32_p_nb2_cpu.json. Elapsed time after 100 steps 51.935 s (dt 0.5191 -> 0.5195 s), distance 519 m; max(r)/b at step 0 = 1.0000 (the pulse centre x2 = 1.0 km / z = 1.5 km is a cell centre on this grid).
