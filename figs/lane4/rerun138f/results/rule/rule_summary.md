# lane-4 rule pass at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5, driver gates_l4_rule.py 728e28a8 (sha256 5957d6c6acc30d91eea20dec7950c74f3f9b3e19eef7894c2768801e45d5d38b)

Same packages as the first pass (no rebuild). Command: `python gates_l4_rule.py --snapy <worktree> --arm <arm> --device <cpu|cuda> --steps 100 [--dry] [--inject-eps e] --deckdir <dir> --out <json>`.
Driver-written decks: moist == my committed aam/lane4/decks byte for byte (3/3); dry == Jiachen's tools/lane4/decks/dry-*.yaml byte for byte (3/3, CPU and CUDA).

Gate 2 (rule): cell_drift = max_i |r_i(N)/r_i(0) - 1|; limit = k (u_64 + u_32 D) for keyon32, k u_32 for keyon32tr32, k u_64 for keyoff64; k = 64 (N=1), 640 (N=100); D over steps 0..N at step ends (1..N also shown).

| deck | arm | device | N | cell drift | D 0..N | D 1..N | limit (0..N) | headroom | pass | gate 3 neg | N=0 offset vs mean r0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moist | keyoff64 | cpu | 1 | 2.220e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 32x | True/True | 0 | 0.000e+00 |
| moist | keyoff64 | cpu | 100 | 4.441e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 16x | True/True | 0 | 0.000e+00 |
| moist | keyoff64 | cuda | 1 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 0 | 0.000e+00 |
| moist | keyoff64 | cuda | 100 | 4.330e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 16x | True/True | 0 | 0.000e+00 |
| moist | keyon32 | cpu | 1 | 1.447e-09 | 1.3858e-02 | 1.3695e-02 | 5.29e-08 | 37x | True/True | 0 | 5.020e-10 |
| moist | keyon32 | cpu | 100 | 8.479e-09 | 1.3858e-02 | 1.3695e-02 | 5.29e-07 | 62x | True/True | 0 | 5.020e-10 |
| moist | keyon32 | cuda | 1 | 3.803e-10 | 1.3858e-02 | 1.3695e-02 | 5.29e-08 | 139x | True/True | 0 | 5.020e-10 |
| moist | keyon32 | cuda | 100 | 8.186e-09 | 1.3858e-02 | 1.3695e-02 | 5.29e-07 | 65x | True/True | 0 | 5.020e-10 |
| moist | keyon32tr32 | cpu | 1 | 9.806e-08 | 1.3858e-02 | 1.3695e-02 | 3.81e-06 | 39x | True/True | 0 | 5.688e-08 |
| moist | keyon32tr32 | cpu | 100 | 1.173e-06 | 1.3858e-02 | 1.3695e-02 | 3.81e-05 | 33x | True/True | 0 | 5.688e-08 |
| moist | keyon32tr32 | cuda | 1 | 6.048e-08 | 1.3858e-02 | 1.3695e-02 | 3.81e-06 | 63x | True/True | 0 | 5.688e-08 |
| moist | keyon32tr32 | cuda | 100 | 7.612e-07 | 1.3858e-02 | 1.3695e-02 | 3.81e-05 | 50x | True/True | 0 | 5.688e-08 |
| dry | keyoff64 | cpu | 1 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 0 | 0.000e+00 |
| dry | keyoff64 | cpu | 100 | 3.997e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 18x | True/True | 0 | 0.000e+00 |
| dry | keyoff64 | cuda | 1 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 0 | 0.000e+00 |
| dry | keyoff64 | cuda | 100 | 5.107e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 14x | True/True | 0 | 0.000e+00 |
| dry | keyon32 | cpu | 1 | 5.281e-10 | 1.2401e-02 | 1.2142e-02 | 4.73e-08 | 90x | True/True | 0 | 3.380e-10 |
| dry | keyon32 | cpu | 100 | 1.047e-08 | 1.2401e-02 | 1.2142e-02 | 4.73e-07 | 45x | True/True | 0 | 3.380e-10 |
| dry | keyon32 | cuda | 1 | 4.359e-10 | 1.2401e-02 | 1.2142e-02 | 4.73e-08 | 109x | True/True | 0 | 3.380e-10 |
| dry | keyon32 | cuda | 100 | 1.049e-08 | 1.2401e-02 | 1.2142e-02 | 4.73e-07 | 45x | True/True | 0 | 3.380e-10 |
| dry | keyon32tr32 | cpu | 1 | 1.197e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-06 | 32x | True/True | 0 | 5.079e-08 |
| dry | keyon32tr32 | cpu | 100 | 1.240e-06 | 1.2401e-02 | 1.2142e-02 | 3.81e-05 | 31x | True/True | 0 | 5.079e-08 |
| dry | keyon32tr32 | cuda | 1 | 8.062e-08 | 1.2401e-02 | 1.2142e-02 | 3.81e-06 | 47x | True/True | 0 | 5.079e-08 |
| dry | keyon32tr32 | cuda | 100 | 7.258e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-05 | 53x | True/True | 0 | 5.079e-08 |

CUDA moist run1 == run2: gates, rule block and bounds identical (JSON equality) for all three arms. Rule-pass plain drifts == first-pass drifts (same decks, same packages).

Injected mismatch (keyon32, CPU, tracer increment x(1+eps) per stage):

| deck | eps | N | cell drift | limit | headroom | rule pass | gate 3 neg |
|---|---|---|---|---|---|---|---|
| moist | 1.0e-4 | 1 | 9.937e-09 | 5.29e-08 | 5.3x | True | 368 |
| moist | 1.0e-4 | 100 | 3.908e-07 | 5.29e-07 | 1.4x | True | 368 |
| moist | 1.4e-4 | 1 | 1.434e-08 | 5.29e-08 | 3.7x | True | 368 |
| moist | 1.4e-4 | 100 | 5.480e-07 | 5.29e-07 | 1.0x | False | 368 |
| moist | 1.0e-3 | 1 | 1.089e-07 | 5.29e-08 | 0.5x | False | 369 |
| moist | 1.0e-3 | 100 | 3.914e-06 | 5.29e-07 | 0.1x | False | 369 |
| dry | 1.0e-4 | 1 | 1.934e-08 | 4.73e-08 | 2.4x | True | 1017 |
| dry | 1.0e-4 | 100 | 4.053e-07 | 4.73e-07 | 1.2x | True | 1017 |
| dry | 1.4e-4 | 1 | 2.717e-08 | 4.73e-08 | 1.7x | True | 1019 |
| dry | 1.4e-4 | 100 | 5.668e-07 | 4.73e-07 | 0.8x | False | 1019 |
| dry | 1.0e-3 | 1 | 1.955e-07 | 4.73e-08 | 0.2x | False | 1023 |
| dry | 1.0e-3 | 100 | 4.034e-06 | 4.73e-07 | 0.1x | False | 1023 |

Catch threshold at N=100: between 1.0e-4 (passes, headroom 1.4x moist / 1.2x dry) and 1.4e-4 (caught) on both decks; 1e-3 caught at N=1 and N=100. The injection also leaves negative cells (gate 3 catches it independently).
Note: the first dry CUDA loop in run_rule.sh omitted --dry; those three files were moved to results/rule/moist_run3_mislabelled/ (they are moist run3, identical to run1/run2) and the dry CUDA arms were rerun with --dry (run_rule_drycuda.sh).
