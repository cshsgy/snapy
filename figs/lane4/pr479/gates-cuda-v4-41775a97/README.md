# Gate 3 revision (JiachenLiu-Atmos/snapy `lane4/r2-1-gates` at `41775a9735c1e00b6b978191acb1877ac51a1593`): CUDA rerun of the bound deck

Driver `tools/lane4/gates_419_v4.py` and `gate3_limiter_examples.py` at that commit, unchanged. TREE = that checkout (its `src/` is `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`; only `tests/test_reference_column.yaml` is read from it). Imported snapy: a CUDA build of chengcli/snapy `6f3a89f1` (the same package as the 13 earlier runs in `../gates-cuda-6f3a89f1`).

Environment: NVIDIA L40S (CUDA 12.8 toolkit), torch 2.10.0+cu128, pyharp 2.7.17, kintera 2.7.8, Python 3.12, Linux x86_64. One run per command, no repeats.

Commands: `run_gates_v4.sh` (the section-11 commands: bound fixture for keyon32, keyon32tr32, keyon64, keyoff64; the keyon32 `--no-bound` control; the two limiter examples on CUDA for keyon32, keyoff64, keyon64 and on CPU for keyoff64) and `run_gates_v4b.sh` (the `--no-bound` controls of the other three arms, so that every scored arm has its own control). Per-run stdout/stderr in `logs/`.

`score.md` applies section 13 of the note (the S, K rows of the result table, d = 2) to the JSONs with `score_gate3.py`: A(N) = R (S + N K); the run condition C + C_s <= 1 - 4096 eps_t with C_s after both limiters; X valid only with shadow_equal = replay_exact = stages and shadow_equal_at_start; the proposed per-step limit E_n <= S + K + 2 u64 for every step through N; each control against A(N) of the bounded run of the same arm.

Raw numbers from the driver; the scoring is mine.
