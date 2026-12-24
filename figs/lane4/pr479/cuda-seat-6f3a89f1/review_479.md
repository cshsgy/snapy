APPROVE: CUDA seat at head `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b` (tree `ac30a1bb`, base main `5812a1fa`).

**Own diff of the PR against main.** patch(29df4491..e5965464) vs patch(5812a1fa..6f3a89f1) differ only in hunk offsets, the docs conflict resolution in docs/perturbation-form.md (the #482 sentence kept next to the #479 sentence) and tests/CMakeLists.txt context lines: the base update added nothing to the lane-4 change.

**Three-column arm** (the PR's tests/test_reference_column.yaml with the test overrides, filter cfl 1.5, VIC 9, default implicit precision, FP32 key on; L40S and CPU; driver `arm_tracer.py`):

| column | device | steps | negative tracer cell-stages | min s | rejected | interior tracer total, rel drift |
|---|---|---|---|---|---|---|
| FP32 @ main 5812a1fa | cuda | 10 / 100 | 10 / 19 | -1.8e-24 | 0 | -4.4e-14 / -3.0e-14 |
| FP32 @ head 6f3a89f1 | cuda | 10 / 100 | 0 / 0 | 0 | 0 | -4.4e-14 / -3.0e-14 |
| FP64 @ main 5812a1fa | cuda | 10 / 100 | 0 / 0 | 0 | 0 | -1.7e-16 |
| FP64 @ head 6f3a89f1 | cuda | 10 / 100 | 0 / 0 | 0 | 0 | -1.7e-16 |
| FP32 @ main | cpu | 10 / 100 | 17 / 29 | -4.1e-25 | 0 | -4.8e-14 / -5.8e-14 |
| FP32 @ head | cpu | 10 / 100 | 0 / 0 | 0 | 0 | -4.8e-14 / -5.8e-14 |
| FP64 @ main / head | cpu | 10 / 100 | 0 | 0 | 0 | +1.7e-16 |

The tracer register is float32 on main and float64 at the head with FP32 hydro (`tracer_register` in the run summaries); the negative cell-stages on main are the ones the PR removes. The total is the sum of scalar_s x cell volume over interior cells; it drifts at round-off everywhere (an earlier density-weighted number I had posted is withdrawn).

**Hydro and FP32-vs-FP64 drift** (CUDA, 100 steps): FP32 main vs FP32 head: hydro rho, p, v1 bitwise identical, scalar_s differs by 1.5e-16 at most; FP64 main vs FP64 head: identical in every field. FP32 vs FP64 (either head): 3.4e-10 in scalar_s, 1.6e-7 in rho, 1.9e-7 in p, 3.8e-6 m/s in v1, the same for main and head, so the PR adds no drift of its own.

**Key off** (perturbation key removed, same deck, filter cfl 1.5, VIC 9, 10 steps, CPU): main vs head identical in hydro_u, hydro_w, scalar_r and scalar_s, for float64 and float32.

**ctests** at the head with the tree's own python package (CUDA build): `ctest -R 'tracer|booking|wall|perturbation_flux|fp32'`: 37 of 37 passed.

**Not run:** JW06. The new case needs the FP32 path on the PR's own column deck, which the JW06 Earth deck does not exercise; I make no claim about JW06 for this PR.
