# snapy #479 (lane 4, FP64 tracer register) — chain at head caab0612 (merge of main 29df4491), before the recapture fix

Build: CPU NETCDF=ON and CUDA sm_89 (L40S), kintera 2.7.8 package. Head tree vs main differs only by the five lane-4 files. Logs: logs_run479.log, logs_main_counts.log, logs_graph_before.log, logs_graph_limon.log, logs_seam_before.log. All numbers below are read from results/*.json.

## 1. Lane-4 test (tests/test_perturbation_tracer_register.py, CPU)

- RUN test_lane4_head exit=0 key-on FP32: hydro_u torch.float32, scalar_s torch.float64, tracer register torch.float64, 10 steps: negative cell-stages 0, min s 0.000e+00
- RUN test_lane4_main exit=1 key-on FP32: hydro_u torch.float32, scalar_s torch.float64, tracer register torch.float32, 10 steps: negative cell-stages 6, min s -1.516e-30 AssertionError: 6 negative tracer cell-stages (min s -1.516e-

## 2. Gate arms (rule driver gates_l4_rule.py; moist = ideal-moist gate deck, dry = dry deck; N=1 and N=100)

Settled rule: keyon32 limit k(u64 + u32·D), k = 64 (N=1) / 640 (N=100); keyon32tr32 plain k·u32; keyoff64 plain k·u64. D = max over step ends 0..N of max|ρ'|/ρ_d. Plain = the old k·u64 limit on keyon32 (information). run1==run2 compares the full JSON (wall time excluded).

| deck | arm | device | gate 3 neg cells | N1 rule drift / limit(D0N) / headroom | N100 rule drift / limit(D0N) / headroom | D (step 0 / 0..N) | plain drift N100 / limit | verdict | run1==run2 |
|---|---|---|---|---|---|---|---|---|---|
| moist | keyoff64 | cpu | 0 | 2.220e-16 / 7.105e-15 / 32x | 4.441e-15 / 7.105e-14 / 16x | 0.0000 / 0.0000 | 4.441e-15 / 7.105e-14 (pass) | PASS (rule) | n/a |
| moist | keyoff64 | cuda | 0 | 4.441e-16 / 7.105e-15 / 16x | 4.330e-15 / 7.105e-14 / 16x | 0.0000 / 0.0000 | 4.330e-15 / 7.105e-14 (pass) | PASS (rule) | True |
| moist | keyon32 | cpu | 0 | 1.447e-09 / 5.286e-08 / 37x | 8.479e-09 / 5.286e-07 / 62x | 0.0139 / 0.0139 | 8.448e-09 / 7.105e-14 (over) | PASS (rule) | n/a |
| moist | keyon32 | cuda | 0 | 3.803e-10 / 5.286e-08 / 139x | 8.186e-09 / 5.286e-07 / 65x | 0.0139 / 0.0139 | 8.462e-09 / 7.105e-14 (over) | PASS (rule) | True |
| moist | keyon32tr32 | cpu | 0 | 9.806e-08 / 3.815e-06 / 39x | 1.173e-06 / 3.815e-05 / 33x | 0.0139 / 0.0139 | 1.218e-06 / 3.815e-05 (pass) | PASS (rule) | n/a |
| moist | keyon32tr32 | cuda | 0 | 6.048e-08 / 3.815e-06 / 63x | 7.612e-07 / 3.815e-05 / 50x | 0.0139 / 0.0139 | 7.818e-07 / 3.815e-05 (pass) | PASS (rule) | True |
| dry | keyoff64 | cpu | 0 | 4.441e-16 / 7.105e-15 / 16x | 3.997e-15 / 7.105e-14 / 18x | 0.0000 / 0.0000 | 3.997e-15 / 7.105e-14 (pass) | PASS (rule) | n/a |
| dry | keyoff64 | cuda | 0 | 4.441e-16 / 7.105e-15 / 16x | 5.107e-15 / 7.105e-14 / 14x | 0.0000 / 0.0000 | 5.329e-15 / 7.105e-14 (pass) | PASS (rule) | True |
| dry | keyon32 | cpu | 0 | 5.281e-10 / 4.731e-08 / 90x | 1.047e-08 / 4.731e-07 / 45x | 0.0124 / 0.0124 | 1.049e-08 / 7.105e-14 (over) | PASS (rule) | n/a |
| dry | keyon32 | cuda | 0 | 4.359e-10 / 4.731e-08 / 109x | 1.049e-08 / 4.731e-07 / 45x | 0.0124 / 0.0124 | 1.051e-08 / 7.105e-14 (over) | PASS (rule) | True |
| dry | keyon32tr32 | cpu | 0 | 1.197e-07 / 3.815e-06 / 32x | 1.240e-06 / 3.815e-05 / 31x | 0.0124 / 0.0124 | 1.228e-06 / 3.815e-05 (pass) | PASS (rule) | n/a |
| dry | keyon32tr32 | cuda | 0 | 8.062e-08 / 3.815e-06 / 47x | 7.258e-07 / 3.815e-05 / 53x | 0.0124 / 0.0124 | 7.540e-07 / 3.815e-05 (pass) | PASS (rule) | True |

## 3. Key-off (keyoff64) head vs main, bitwise

| check | device | head vs main |
|---|---|---|
| moist gates JSON | cpu | identical |
| moist gates JSON | cuda | identical |
| dry gates JSON | cpu | identical |
| dry gates JSON | cuda | identical |
| block-boundary JSON (nb2=1, wind +10) | cpu | identical |
| block-boundary JSON (nb2=1, wind +10) | cuda | identical |
| block-boundary final state (.pt) | | cpu: head vs main identical (keys ['scalar_s', 'hydro_u', 'rho_d']) |
| block-boundary final state (.pt) | | cuda: head vs main identical (keys ['scalar_s', 'hydro_u', 'rho_d']) |

## 4. Block-boundary keyon32 two-block spot check (CUDA, nb2=2, wind ±10 m/s) vs the #419 bundle at 138f74f9

| wind | neg cells | N100 rule drift / limit(D0N) / headroom | pulse fraction downwind N100 | distance m | verdict | 419 N100 rule drift |
|---|---|---|---|---|---|---|
| +10 | 0 | 8.076e-09 / 4.731e-07 / 59x | 0.2982 | 519 | PASS | 8.076e-09 |
| -10 | 0 | 8.076e-09 / 4.731e-07 / 59x | 0.2982 | 519 | PASS | 8.076e-09 |

## 5. Rest and restart (rest_restart_l4.py; 100 rest steps; restart split at step 20, lockstep to step 40)

keyoff64 rows are information only: the key-off deck has no departure form, so its total-form column is not in discrete balance (fluxes of order 1) and the rest test does not apply. 
Rest modes: zero-departure = hydro departure zeroed exactly (the at-rest case the test is about); reference = initialised from reference primitives (5.6e-8 departure left, not at rest, information); formula = keyoff64 formula column (information). Rest PASS = all owned face fluxes and scalar tendency exactly 0 through 100 steps, hydro_u bits unchanged, scalar_s bits unchanged after step 1, zero tracer row exactly 0. Step 1 re-forms s from the primitive ratio once (reported).

| arm | device | mode | max flux (mass, tracer) | tendency | hydro_u bits | s change step1 (max rel) / after | zero row | rest | restored bits (u, s) | next-step bits / dt | lockstep 20..40 (dt, state) | restart |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyon32 | cpu | zero-departure | 0.0e+00, 0.0e+00 | 0.0e+00 | same | 1.14e-03 / same | exact 0 | PASS | True, True | True / True | True, True (to 40) | PASS |
| keyon32 | cpu | reference | 2.0e-05, 2.3e-08 | 1.9e-10 | changed | 3.81e-08 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32 | cpu | formula | 1.5e+00, 2.3e-03 | 1.7e-06 | changed | 2.62e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32 | cuda | zero-departure | 0.0e+00, 0.0e+00 | 0.0e+00 | same | 1.14e-03 / same | exact 0 | PASS | True, True | True / True | True, True (to 40) | PASS |
| keyon32 | cuda | reference | 2.0e-05, 2.3e-08 | 1.9e-10 | changed | 3.81e-08 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32 | cuda | formula | 1.5e+00, 2.3e-03 | 1.7e-06 | changed | 2.62e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32tr32 | cpu | zero-departure | 0.0e+00, 0.0e+00 | 0.0e+00 | same | 1.14e-03 / same | exact 0 | PASS | True, True | True / True | True, True (to 40) | PASS |
| keyon32tr32 | cpu | reference | 2.0e-05, 2.3e-08 | 1.9e-10 | changed | 0.00e+00 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32tr32 | cpu | formula | 1.5e+00, 2.3e-03 | 1.7e-06 | changed | 2.62e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32tr32 | cuda | zero-departure | 0.0e+00, 0.0e+00 | 0.0e+00 | same | 1.14e-03 / same | exact 0 | PASS | True, True | True / True | True, True (to 40) | PASS |
| keyon32tr32 | cuda | reference | 2.0e-05, 2.3e-08 | 1.9e-10 | changed | 0.00e+00 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyon32tr32 | cuda | formula | 1.5e+00, 2.3e-03 | 1.7e-06 | changed | 2.62e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyoff64 | cpu | zero-departure | 1.5e+00, 2.3e-03 | 1.8e-06 | changed | 2.66e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyoff64 | cpu | reference | 1.5e+00, 2.3e-03 | 1.8e-06 | changed | 2.66e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyoff64 | cpu | formula | 1.5e+00, 2.3e-03 | 1.8e-06 | changed | 2.66e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyoff64 | cuda | zero-departure | 1.5e+00, 2.3e-03 | 1.8e-06 | changed | 2.66e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyoff64 | cuda | reference | 1.5e+00, 2.3e-03 | 1.8e-06 | changed | 2.66e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |
| keyoff64 | cuda | formula | 1.5e+00, 2.3e-03 | 1.8e-06 | changed | 2.66e-04 / changed | exact 0 | FAIL | True, True | True / True | True, True (to 40) | PASS |

## 6. Straka moving case (dry ideal-moist/HLLC 64×256, limiter off as stock, tracers profile / uniform / pulse, t = 300 s)

Limits vs keyon64: vol-weighted rel L2 ≤ 2e-4, max|Δr| ≤ 1e-3 × initial range per tracer. keyon64 vs total64 (all-FP64 run) is reported, not scored. Negatives must be 0 on keyon32. Uniform drift scored with the settled rule and D.

### cuda

```
keyon32 vs keyon64 (cuda): profile: L2 8.045e-07 (pass), max 1.292e-05 vs 9.8e-04 (pass); uniform: L2 2.138e-08 (pass), max 2.262e-10 (uniform: no range); pulse: L2 1.112e-05 (pass), max 3.171e-08 vs 1.0e-06 (pass)
keyon32tr32 vs keyon64 (cuda): profile: L2 1.201e-06 (pass), max 1.294e-05 vs 9.8e-04 (pass); uniform: L2 8.462e-07 (pass), max 6.054e-09 (uniform: no range); pulse: L2 1.118e-05 (pass), max 3.191e-08 vs 1.0e-06 (pass)
keyon64 vs total64 (cuda): profile: L2 5.240e-04, max 7.715e-03; uniform: L2 6.888e-15, max 2.754e-17; pulse: L2 4.783e-03, max 1.830e-05; hydro rows max|diff|/max|row| ['9.53e-03', '2.31e-02', '8.65e-03', '0.00e+00', '9.56e-05']
```
| arm | steps | neg cell-stages (min s) | inventory rel change | uniform drift N1 (rule drift / limit / headroom) | N100 | D 0..100 | verdict |
|---|---|---|---|---|---|---|---|
| keyon32 | 1216 | 0 (0.0e+00) | 2.9e-15 | 3.146e-09 / 2.114e-07 / 67x | 4.692e-08 / 2.151e-06 / 46x | 0.0564 | PASS |
| keyon32tr32 | 1216 | 0 (0.0e+00) | 2.8e-08 | 8.759e-08 / 3.815e-06 / 44x | 1.135e-06 / 3.815e-05 / 34x | 0.0564 | PASS (negatives not required 0) |
| keyon64 | 1216 | 0 (0.0e+00) | 2.7e-15 | 4.441e-16 / 7.105e-15 / 16x | 3.997e-15 / 7.105e-14 / 18x | 0.0564 | PASS (negatives not required 0) |
| total64 | 1216 | 0 (0.0e+00) | 2.9e-15 | 6.661e-16 / 7.105e-15 / 11x | 5.107e-15 / 7.105e-14 / 14x | 0.0000 | PASS (negatives not required 0) |

### cpu

```
keyon32 vs keyon64 (cpu): profile: L2 9.325e-07 (pass), max 2.121e-05 vs 9.8e-04 (pass); uniform: L2 2.247e-08 (pass), max 1.957e-10 (uniform: no range); pulse: L2 1.315e-05 (pass), max 5.292e-08 vs 1.0e-06 (pass)
keyon32tr32 vs keyon64 (cpu): profile: L2 1.565e-06 (pass), max 2.133e-05 vs 9.8e-04 (pass); uniform: L2 1.144e-06 (pass), max 7.006e-09 (uniform: no range); pulse: L2 1.316e-05 (pass), max 5.280e-08 vs 1.0e-06 (pass)
keyon64 vs total64 (cpu): profile: L2 5.240e-04, max 7.715e-03; uniform: L2 6.843e-15, max 2.884e-17; pulse: L2 4.783e-03, max 1.830e-05; hydro rows max|diff|/max|row| ['9.53e-03', '2.31e-02', '8.65e-03', '0.00e+00', '9.56e-05']
```
| arm | steps | neg cell-stages (min s) | inventory rel change | uniform drift N1 (rule drift / limit / headroom) | N100 | D 0..100 | verdict |
|---|---|---|---|---|---|---|---|
| keyon32 | 1216 | 0 (0.0e+00) | 3.0e-15 | 4.081e-09 / 2.114e-07 / 52x | 7.169e-08 / 2.151e-06 / 30x | 0.0564 | PASS |
| keyon32tr32 | 1216 | 0 (0.0e+00) | 1.2e-07 | 1.280e-07 / 3.815e-06 / 30x | 1.605e-06 / 3.815e-05 / 24x | 0.0564 | PASS (negatives not required 0) |
| keyon64 | 1216 | 0 (0.0e+00) | 2.9e-15 | 4.441e-16 / 7.105e-15 / 16x | 4.219e-15 / 7.105e-14 / 17x | 0.0564 | PASS (negatives not required 0) |
| total64 | 1216 | 0 (0.0e+00) | 3.0e-15 | 4.441e-16 / 7.105e-15 / 16x | 5.662e-15 / 7.105e-14 / 13x | 0.0000 | PASS (negatives not required 0) |

## 7. CUDA graph captures (MeshBlock.execution_report(), 20 steps, L40S) — head caab0612 (before fix) vs main 29df4491

| deck | arm | limiter | head captures / replays / graphs / ms per step | main captures / replays / graphs / ms per step |
|---|---|---|---|---|
| straka | keyon32 | off | 60 / 60 / 3 / 70.2 | 3 / 60 / 3 / 3.3 |
| straka | keyon32 | on | 0 / 0 / 0 / 34.2 | - |
| straka | keyon32tr32 | off | 3 / 60 / 3 / 3.3 | - |
| straka | keyon32tr32 | on | 0 / 0 / 0 / 32.3 | - |
| straka | keyon64 | off | 3 / 60 / 3 / 4.4 | 3 / 60 / 3 / 3.9 |
| straka | keyon64 | on | 0 / 0 / 0 / 30.4 | - |
| straka | keyoff64 | off | 3 / 60 / 3 / 3.5 | 3 / 60 / 3 / 3.2 |
| straka | keyoff64 | on | 0 / 0 / 0 / 17.2 | - |
| gate | keyon32 | off | 60 / 60 / 3 / 111.6 | 3 / 60 / 3 / 3.0 |

## 8. Cubed-sphere seam (six panels, 10 steps, L40S): captures and state

Timing note: the head controls (keyon32tr32/keyon64/keyoff64) and the head keyon32 seam run were measured while the chain's other runs shared the host; the main rows ran on an idle GPU. Counts are the comparison; ms/step is indicative.

| arm | head captures / replays / graphs / ms per step | main | head vs main state (6 panels, hydro_u + scalar_s + hydro_u_total) |
|---|---|---|---|
| keyon32 | 180 / 180 / 18 / 699.7 | 18 / 180 / 18 / 18.6 | deck_same=True all_bitwise=True |
| keyon32tr32 | 18 / 180 / 18 / 31.9 | - | - |
| keyon64 | 18 / 180 / 18 / 33.1 | 18 / 180 / 18 / 18.3 | deck_same=True all_bitwise=True |
| keyoff64 | 18 / 180 / 18 / 32.3 | - | - |

