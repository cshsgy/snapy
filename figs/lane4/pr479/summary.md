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


## 9. Fix head bb91d9d0b86a4e9581142c22a889a22367a6a5d3 (tree a7aee266; e509a6c1 = Xinyue's C+W, 4 src files +13/-2, + booking tests +205; bb91d9d0 = comments/docs + one rejoined line) — run_after.sh, 17:56-18:13 UTC, L40S

- Lane-4 test at the fix head (CPU): GREEN (hydro_u float32, scalar_s float64, tracer register float64, 0 negative cell-stages). Main: RED (section 1).
- Booking tests (tests/test_prescribed_after_sources, ctest -V): build-cu: 10 tests ran, 100 % passed — [       OK ] FluxRegister.a_prescribed_wall_temperature_conducts_in_a_full_step (13 ms);[       OK ] FluxRegister.a_source_post_on_the_walls_does_not_reach_du (13 ms);[       OK ] FluxRegister.a_source_post_on_the_walls_is_prescribed_again (19 ms);[       OK ] FluxRegister.keyed_booking_buffers_stay_in_place (24 ms);[       OK ] FluxRegister.keyed_hydro_wall_bookings_survive_the_tracer (27 ms);[       OK ] FluxRegister.keyed_stages_are_captured_once_on_cuda (84 ms);[       OK ] FluxRegister.keyed_tracer_wall_bookings_are_fp64 (25 ms);[       OK ] FluxRegister.keyed_tracer_wall_bookings_survive_the_hydro (26 ms);[       OK ] FluxRegister.keyed_wall_bookings_on_cuda (504 ms);[       OK ] FluxRegister.the_written_mark_follows_the_writers (5 ms);. Printed by the CUDA cases: captures 3 replays 12 eager 0;hydro wall total   -6062.3495178222656 analytic -6062.3499999999995 relative error -7.954e-08;tracer stage rate  -866.04999999999995 analytic -866.05000000000007 relative error -1.110e-16;. build-cpu: 100 % passed, the two CUDA cases skipped — [       OK ] FluxRegister.a_prescribed_wall_temperature_conducts_in_a_full_step (16 ms);[       OK ] FluxRegister.a_source_post_on_the_walls_does_not_reach_du (16 ms);[       OK ] FluxRegister.a_source_post_on_the_walls_is_prescribed_again (21 ms);[       OK ] FluxRegister.keyed_booking_buffers_stay_in_place (30 ms);[       OK ] FluxRegister.keyed_hydro_wall_bookings_survive_the_tracer (33 ms);[       OK ] FluxRegister.keyed_tracer_wall_bookings_are_fp64 (32 ms);[       OK ] FluxRegister.keyed_tracer_wall_bookings_survive_the_hydro (32 ms);[       OK ] FluxRegister.the_written_mark_follows_the_writers (6 ms);[  SKIPPED ] FluxRegister.keyed_stages_are_captured_once_on_cuda;[  SKIPPED ] FluxRegister.keyed_stages_are_captured_once_on_cuda (0 ms);[  SKIPPED ] FluxRegister.keyed_wall_bookings_on_cuda;[  SKIPPED ] FluxRegister.keyed_wall_bookings_on_cuda (0 ms);
- Key-off (keyoff64) fix head vs main 29df4491: gates JSON moist + dry CPU/CUDA identical; block-boundary JSON CPU/CUDA identical; final state (.pt) CPU identical, CUDA identical.
- keyon32 gate arms, CUDA, settled rule: moist neg 0, N1 3.803e-10 / 5.286e-8 (139x), N100 8.186e-9 / 5.286e-7 (65x); dry neg 0, N1 4.359e-10 / 4.731e-8 (109x), N100 1.049e-8 / 4.731e-7 (45x); rule and inventory pass; N100 drifts identical to the caab0612 runs.
- CUDA stage-graph captures, 20 steps (before -> after): Straka keyon32 60 -> 3 captures (60 replays, 3 graphs, 3.27 ms/step); gate keyon32 60 -> 3 (2.97 ms); keyon32tr32 3 -> 3; keyon64 3 -> 3; keyoff64 3 -> 3.
- Six-panel sphere, 10 steps (before -> after): keyon32 180 -> 18 captures (180 replays, 18 graphs); keyon32tr32 18 -> 18; keyon64 18 -> 18; keyoff64 18 -> 18; neg 0, nan 0. State: all four arms bitwise identical to both saved caab0612 sets (seam_before_<arm>.pt and seam_idle_head_<arm>.pt), all six panels, hydro_u + scalar_s + hydro_u_total; keyon32 run1 == run2 bitwise.
- Sphere 50 steps, fix head and main 29df4491 alternating, two repeats: keyon32 fix 18.3 / 16.6 ms vs main 17.7 / 18.2; keyon64 fix 19.2 / 17.6 vs main 18.4 / 19.7 (captures 18 everywhere): equal within the spread; before the fix keyon32 was 1722 ms.
- STATECMP vs caab0612 (torch.equal per tensor): 16 gate states (moist + dry x keyoff64, keyon32, keyon32tr32, keyon64 x CPU, CUDA; 100 steps) all identical; 8 straka_short states (four arms x CPU, CUDA; 20 steps) all identical; DECKSHA same for all 16 gate decks.
- Rest step-1 location at the fix head (keyon32, zero-departure, CPU and CUDA): full-array 1.143e-3 in ghost cells only (102 / 96), owned cells 28 / 24 at 1.43e-16 rel; hydro_u bits unchanged; rest PASS, restart PASS — unchanged from caab0612 and main.
- Probe (Xinyue's probe_gpu.cpp sha256 c68dfa2f, block on the GPU, FP32 key on, FP64 tracer): fix head (-DCAND_C): hydro wall total -1999.9915771484375 vs -2000 (limiter off and on; F(tracer)=Double); FP64 tracer total -2666.6666666666661 vs -2666.6666666666665 (rel -1.7e-16; batch Float/Double, amounts Float/Double). main 8ae4aab0 (no -DCAND_C): hydro -1999.9915771484375 (same bits); tracer -2666.6669921875 booked in FP32 (rel +1.22e-7).
