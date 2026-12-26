# Heat left by the one-pass limit: measured size, and a heat-carrying variant of rule D

Column model of design A (`two.py` of local commit 190c958f94a59355a4178cde9d67215704a320d4, on pushed head a3a8ee4b5c612a94611080d1b3bfb947db5dcbcc), closure on, one-pass limit on, CPU, FP64. No clouds, one block. Not a snapy build of A.
Rule file saved before the first run: `RULE-heat-variant.md`, SHA-256 91da238cf6b8381614772698d0311035301b826b9d39e68af673c4c7421ae003, 2026-12-26T07:08:54Z.

## Result
- **D's 5.63 K is not a real 5.63 K error.** It stands for at most 2.2 K in one solve and 1.5 K over the run in that case. The largest over D's cases is 2.3 K, both for one solve and over a run.
- **It is still a real effect, and D has larger errors from elsewhere.** The peak temperature error in the two 0.95/0.05 cases is 8.5 and 11.0 K; with the leftover heat taken out by V it is 8.6 and 9.5 K. So most of it does not come from this heat. Its cause was not tested.
- **V does not fix it.** It lowers the peak error in one of the four D cases (-1.44 K) and raises it in three (+0.05 to +0.08 K). It misses limit 2 as D does.
- **The size depends on a convention** for D and P. The explicit flux has only a total heat; its pressure work belongs to no gas. With another split (each gas at its own reconstructed face temperature) D's largest effect is 1.0 K instead of 2.3 K, and it changes sign in three of four cases. For B there is no such freedom: its face heat is known per gas.
- **The bound's condition is weaker than stated earlier.** The one-sign check covers the gases' own shares, not the pressure work. On D's worst faces those shares add up to the opposite sign of E, so the bound is not proven there under every split. In `mv:.95:.05:0:40:11.25:5` 2 of D's 19 faces have mixed shares: no bound exists on those. P has 1 and 2 such faces in the two 0.95/0.05 cases. The largest bound is not on a mixed face in any case. No measured value (either split) exceeded its bound.

## The present limit already does what main does
`two.py` limit() removes the withheld gas's donor-CELL enthalpy and kinetic energy from the face. Main does the same (`src/hydro/flux_positivity.cpp:104-156` at 5c9370f02d5034fec7521b1c0c0f11aec6ca56de, `hspec` and velocity of the donor cell). Copying main changes nothing. V therefore takes the heat of the face flux: h*_n = cp_n T* + w^2/2 with one T* for all gases, set so that sum F_n h*_n = G. This is consistent and conserves energy, but it is a choice. T* stayed between 337 and 357 K in V's runs.

## Variant V against limits 1 to 6

| limit | V | how far it was tested |
|---|---|---|
| 1 layer temperature | met, at most +2.7e-6 K over D | weak test: the limit withholds gas in one solve of each `em` run and never in `ep` |
| 2 bound under 0.1 K | **MISSED**: 5.48 / 3.55 K, 4.04 / 2.95 K, 0.136 / 0.095 K, 0.103 / 0.073 K (solve / run) | same four cases as D (5.63, 4.72, 0.136, 0.103 K) |
| 3 contacts against K, 1e-9 K | **MISSED as written**: last error up to 2.3e-7 K above K's in 3 of 9; peak met | V equals D bit for bit here because the limit never acts. It is D's own miss, see below |
| 4 growth | met, closure on: filter on, largest growth 1.000007, largest transient 0.9989 of K's (144 starts); filter off, 1.00000002, the same bits as D (144 starts) | the limit acts in 0 of 144 starts with the filter on (above round-off in 0), in none with it off |
| 5 conservation, positivity | met: 4.7e-15; lowest mass fraction -1.1e-20 | all 31 cases |
| 6 species extremes | met: nothing above D at step ends; at most 0.017 % of the jump inside a step | all 31 cases |

Also flagged if over 0.1 K above D on a new case: none (largest +0.084 K).

**D itself misses limit 3 as written**: over the 51 recorded contacts its last error is above K's by more than 1e-9 K in 24 drifting ones, by at most 2.3e-7 K. Its peak error is never above. Read from the saved records of job-92227797; not said before.

## Checks
- D, B and P reruns equal the saved records in every field but time: 51 of 51 in the main runs, and again in the 40 recorder runs.
- After the rule was saved, `hv.py` was corrected once before its first complete run (an array shape in a recorded value). After the results, two recorders were added in copies (`hv_split.py`, `hv_b.py`: other split, B's shares). No formula, case or limit changed.
- `hv_split.py` listed wrong shares and bounds for B only; `hv_b.py` corrects them, and the B rows below come from it. The measured values did not change.

## Not run
V on B or P (out of scope); 42 of the 51 contacts and the other new cases for V, where D's limit never acts, so that V equals D; the split of the pressure work beyond the two shown; what causes the rest of the 8 to 11 K; methane cases, clouds, the filter in these cases, several blocks, CUDA, snapy build of A.

## 1. Bound and measured effect, every new case over 0.1 K

Withheld: kg/m2 (H2, He, water), and % of the donor cell, at the face of the largest measured effect. dT is T(limit as it is) - T(withheld gas takes the face heat). "Other split": the same with each gas at its own reconstructed face temperature (added after the results).

| rule | case | bound, solve / run | measured, one solve | step.stage, face, cell | withheld | shares H2, He, water | measured, one step | other split, one solve | faces withheld / with explicit heat / E against the shares / mixed | peak error, ref | same, start or exact 348 K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D | `mv:.95:.05:-10:40:11.25:5` | 5.63 / 3.69 | -2.17 | 1.3, 192/193, 193 | 0.054, 0.019, 0 (4.3, 1.5, 0 %) | 0.82, 0.09, 0.09 | 1.64 | +0.604 | 21 / 20 / 12 / 0 | -8.52 | 8.54 |
| D | `mv:.95:.05:0:40:11.25:5` | 4.72 / 3.41 | -2.32 | 1.3, 192/193, 193 | 4.5, 1.6, 0 (4.2, 1.5, 0 %) | 0.81, 0.10, 0.09 | 1.56 | -1 | 19 / 19 / 10 / 2 | -10.98 | 10.98 |
| D | `mv:.8:0:-10:40:11.25:5` | 0.136 / 0.095 | -0.124 | 1.3, 192/193, 193 | 0.065, 0.023, 0 (1.2, 0.42, 0 %) | 0.84, 0.10, 0.06 | 0.0845 | +0.0541 | 2 / 2 / 1 / 0 | +4.25 | 4.24 |
| D | `mv:.8:.05:-10:40:11.25:5` | 0.103 / 0.0732 | -0.0935 | 1.3, 192/193, 193 | 0.052, 0.018, 0 (0.96, 0.34, 0 %) | 0.83, 0.10, 0.07 | 0.0636 | +0.0421 | 2 / 2 / 1 / 0 | +4.45 | 4.43 |
| B | `mv:.95:.05:-10:40:11.25:5` | 0.695 / 1.07 | +0.527 | 1.3, 193/194, 194 | 0.027, 0.0093, 0 (3.7, 1.3, 0 %) | 0.84, 0.10, 0.06 | 0.345 | same | 23 / 0 / 0 / 0 | +16.29 | 16.26 |
| B | `mv:.95:.05:0:40:11.25:5` | 0.791 / 1.16 | -0.791 | 2.3, 194/195, 194 | 1.2, 0.42, 0 (2, 0.69, 0 %) | 0.84, 0.11, 0.05 | 0.539 | same | 17 / 0 / 0 / 0 | +16.88 | 16.88 |
| B | `mv:.95:.05:-10:-40:11.25:5` | 2.19 / 1.86 | +2.02 | 2.2, 189/190, 189 | 0, 0, -0.51 (0, 0, 40 %) | 0.42, 0.05, 0.53 | 0.481 | same | 39 / 0 / 0 / 0 | -9.07 | 9.04 |
| B | `mv:.95:.05:0:-40:11.25:5` | 2.17 / 1.57 | +1.96 | 2.2, 189/190, 189 | 0, 0, -45 (0, 0, 40 %) | 0.43, 0.05, 0.52 | 0.304 | same | 37 / 0 / 0 / 0 | -9.34 | 9.34 |
| B | `mv:.8:0:-10:-40:11.25:5` | 0.738 / 0.452 | +0.605 | 2.2, 189/190, 189 | 0, 0, -1.8 (0, 0, 31 %) | 0.66, 0.08, 0.26 | 0.136 | same | 50 / 0 / 0 / 0 | -7.45 | 7.44 |
| B | `mv:.8:0:0:-40:11.25:5` | 0.71 / 0.413 | +0.577 | 2.2, 189/190, 189 | 0, 0, -23 (0, 0, 31 %) | 0.66, 0.08, 0.25 | 0.129 | same | 48 / 0 / 0 / 0 | -7.35 | 7.35 |
| B | `mv:.8:.05:-10:-40:11.25:5` | 0.706 / 0.427 | +0.569 | 2.2, 189/190, 189 | 0, 0, -1.8 (0, 0, 30 %) | 0.66, 0.08, 0.26 | 0.126 | same | 35 / 0 / 0 / 0 | -7.23 | 7.23 |
| B | `mv:.8:.05:0:-40:11.25:5` | 0.676 / 0.39 | +0.541 | 2.2, 189/190, 189 | 0, 0, -22 (0, 0, 30 %) | 0.66, 0.08, 0.26 | 0.121 | same | 32 / 0 / 0 / 0 | -7.13 | 7.13 |
| P | `mv:.95:.05:-10:40:11.25:5` | 3.17 / 2.9 | -2.16 | 1.3, 192/193, 193 | 0.053, 0.019, 0 (4.3, 1.5, 0 %) | 0.81, 0.09, 0.09 | 1.46 | +0.877 | 23 / 22 / 9 / 1 | -9.65 | 9.66 |
| P | `mv:.95:.05:0:40:11.25:5` | 2.61 / 2.58 | -2.31 | 1.3, 192/193, 193 | 4.5, 1.6, 0 (4.2, 1.5, 0 %) | 0.81, 0.10, 0.09 | 1.55 | -0.999 | 17 / 16 / 5 / 2 | -8.71 | 8.71 |
| P | `mv:.8:0:-10:40:11.25:5` | 0.14 / 0.096 | -0.128 | 1.3, 192/193, 193 | 0.067, 0.024, 0 (1.3, 0.44, 0 %) | 0.84, 0.10, 0.06 | 0.0871 | +0.0578 | 2 / 2 / 1 / 0 | +4.06 | 4.05 |
| P | `mv:.8:.05:-10:40:11.25:5` | 0.108 / 0.0754 | -0.098 | 1.3, 192/193, 193 | 0.055, 0.019, 0 (1, 0.35, 0 %) | 0.83, 0.10, 0.07 | 0.0666 | +0.0457 | 2 / 2 / 1 / 0 | +4.24 | 4.22 |

Place of the largest bound (step.stage, face, cell) and what was measured in that cell:

| rule | case | bound | place | withheld | shares | E, J/m2 | sum of the shares, J/m2 | T* / T_face / T_donor | measured there |
|---|---|---|---|---|---|---|---|---|---|
| D | `mv:.95:.05:-10:40:11.25:5` | 5.63 | 3.2, 193/194, 194 | 0.047, 0.015, 0 | 0.35, 0.04, 0.61 | -8.43e+04 | 2.34e+04 | 350.1 / 366.3 / 362.8 | -2.15 |
| D | `mv:.95:.05:0:40:11.25:5` | 4.72 | 3.2, 193/194, 194 | 3.4, 1.1, 0 | 0.34, 0.04, 0.62 | -6.71e+06 | 1.02e+06 | 350.8 / 364.9 / 363.0 | -1.74 |
| D | `mv:.8:0:-10:40:11.25:5` | 0.136 | 1.3, 192/193, 193 | 0.065, 0.023, 0 | 0.84, 0.10, 0.06 | -1.34e+05 | 5.68e+04 | 349.8 / 354.6 / 353.1 | -0.124 |
| D | `mv:.8:.05:-10:40:11.25:5` | 0.103 | 1.3, 192/193, 193 | 0.052, 0.018, 0 | 0.83, 0.10, 0.07 | -1.25e+05 | 5.48e+04 | 349.8 / 354.3 / 352.8 | -0.0935 |
| B | `mv:.95:.05:-10:40:11.25:5` | 0.695 | 1.3, 193/194, 193 | 0.027, 0.0093, 0 | 0.84, 0.10, 0.06 | 2.48e+04 | 2.48e+04 | 344.4 / 344.4 / 339.9 | -0.215 |
| B | `mv:.95:.05:0:40:11.25:5` | 0.791 | 2.3, 194/195, 194 | 1.2, 0.42, 0 | 0.84, 0.11, 0.05 | 3.42e+06 | 3.42e+06 | 343.5 / 343.5 / 336.0 | -0.791 |
| B | `mv:.95:.05:-10:-40:11.25:5` | 2.19 | 2.2, 189/190, 190 | 0, 0, -0.51 | 0.42, 0.05, 0.53 | -3.91e+04 | -3.91e+04 | 338.8 / 338.8 / 330.7 | -0.554 |
| B | `mv:.95:.05:0:-40:11.25:5` | 2.17 | 2.2, 189/190, 190 | 0, 0, -45 | 0.43, 0.05, 0.52 | -3.35e+06 | -3.35e+06 | 338.9 / 338.9 / 330.8 | -0.482 |
| B | `mv:.8:0:-10:-40:11.25:5` | 0.738 | 2.2, 189/190, 190 | 0, 0, -1.8 | 0.66, 0.08, 0.26 | -1.67e+05 | -1.67e+05 | 342.9 / 342.9 / 338.1 | -0.224 |
| B | `mv:.8:0:0:-40:11.25:5` | 0.71 | 2.2, 189/190, 190 | 0, 0, -23 | 0.66, 0.08, 0.25 | -2.08e+06 | -2.08e+06 | 343.0 / 343.0 / 338.2 | -0.205 |
| B | `mv:.8:.05:-10:-40:11.25:5` | 0.706 | 2.2, 189/190, 190 | 0, 0, -1.8 | 0.66, 0.08, 0.26 | -1.61e+05 | -1.61e+05 | 343.2 / 343.2 / 338.5 | -0.205 |
| B | `mv:.8:.05:0:-40:11.25:5` | 0.676 | 2.2, 189/190, 190 | 0, 0, -22 | 0.66, 0.08, 0.26 | -2e+06 | -2e+06 | 343.3 / 343.3 / 338.7 | -0.189 |
| P | `mv:.95:.05:-10:40:11.25:5` | 3.17 | 2.2, 193/194, 194 | 0.071, 0.025, 0 | 0.62, 0.08, 0.31 | -3.55e+04 | -1.98e+04 | 350.0 / 352.7 / 356.1 | -1.55 |
| P | `mv:.95:.05:0:40:11.25:5` | 2.61 | 3.2, 193/194, 194 | 2.3, 0.71, 0 | 0.30, 0.04, 0.66 | -3.52e+06 | 8.92e+05 | 351.4 / 359.5 / 357.8 | -1.3 |
| P | `mv:.8:0:-10:40:11.25:5` | 0.14 | 1.3, 192/193, 193 | 0.067, 0.024, 0 | 0.84, 0.10, 0.06 | -1.32e+05 | 5.81e+04 | 350.1 / 354.9 / 353.3 | -0.128 |
| P | `mv:.8:.05:-10:40:11.25:5` | 0.108 | 1.3, 192/193, 193 | 0.055, 0.019, 0 | 0.83, 0.10, 0.07 | -1.23e+05 | 5.61e+04 | 350.0 / 354.5 / 353.0 | -0.098 |

Reference: explicit scheme at 0.3125 s; halving its step moves it by at most 0.0015 K in these ten cases.

## 2. D with and without variant V

| case | peak error against ref, D | V | change | whole run, largest T(D) - T(V): any step / end | V bound, solve / run | limit 6: over D at step ends / inside, % of jump | conservation | lowest mass fraction |
|---|---|---|---|---|---|---|---|---|
| `mv:.95:.05:-10:40:11.25:5` | 8.523 | 8.572 | +0.049 | 1.47 / 0.972 | 5.48 / 3.55 | 0.0000 / 0.0166 | 4.6e-16 | 0.0072 |
| `mv:.95:.05:0:40:11.25:5` | 10.983 | 9.541 | -1.442 | 2.27 / 1.16 | 4.04 / 2.95 | 0.0000 / 0.0007 | 5.0e-16 | 0.0078 |
| `mv:.8:0:-10:40:11.25:5` | 4.249 | 4.333 | +0.084 | 0.0845 / 0.00785 | 0.136 / 0.0951 | 0.0000 / 0.0045 | 3.9e-16 | 0 |
| `mv:.8:.05:-10:40:11.25:5` | 4.448 | 4.511 | +0.064 | 0.0636 / 0.00438 | 0.103 / 0.0732 | 0.0000 / 0.0022 | 2.8e-16 | 0.04 |
| `mv:.95:.05:-10:-40:11.25:5` | 3.182 | 3.182 | +0.000 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 4.0e-16 | 0.013 |
| `mv:.95:.05:0:-40:11.25:5` | 3.269 | 3.269 | +0.000 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 5.0e-16 | 0.013 |
| `mv:.8:0:-10:-40:11.25:5` | 2.368 | 2.368 | +0.000 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 3.9e-16 | 0 |
| `mv:.8:0:0:-40:11.25:5` | 2.653 | 2.653 | +0.000 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 6.5e-16 | 0 |
| `mv:.8:.05:-10:-40:11.25:5` | 2.283 | 2.283 | +0.000 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 4.2e-16 | 0.043 |
| `mv:.8:.05:0:-40:11.25:5` | 2.572 | 2.572 | +0.000 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 3.9e-16 | 0.043 |
| `mv:.8:.05:0:40:11.25:5` | 4.966* | 5.005* | +0.04 | 0.0396 / 0.00322 | 0.0642 / 0.0442 | 0.0000 / 0.0000 | 3.9e-16 | 0.041 |
| `mv:.8:0:0:40:11.25:5` | 4.787* | 4.844* | +0.057 | 0.0572 / 0.00451 | 0.0922 / 0.0657 | 0.0000 / 0.0004 | 6.5e-16 | 0 |
| `mv:.8:0:0:4:112.5:20` | 0.1489* | 0.1489* | +0 | 0 / 0 | 0.000822 / 0.000563 | 0.0000 / 0.0000 | 1.6e-15 | -1.1e-20 |
| `mv:.8:0:0:-4:62.5:20` | 0.1597* | 0.1597* | +0 | 0 / 0 | 1.32e-06 / 1.09e-06 | 0.0000 / 0.0000 | 1.6e-15 | -1.1e-45 |
| `mv:.8:0:0:-4:112.5:20` | 0.1163* | 0.1163* | +0 | 0 / 0 | 1.04e-07 / 1.73e-08 | 0.0000 / 0.0000 | 1.5e-15 | -1.4e-43 |
| `mv:.8:0:-10:4:62.5:20` | 0.1232* | 0.1232* | +0 | 0 / 0 | 2.62e-13 / 8.57e-14 | 0.0000 / 0.0000 | 1.2e-15 | -4.2e-24 |
| `mv:.8:0:-10:4:112.5:20` | 0.08213* | 0.08213* | +0 | 0 / 0 | 0.000212 / 3.53e-05 | 0.0000 / 0.0000 | 1.2e-15 | -1.1e-21 |
| `mv:.8:0:-10:-4:112.5:20` | 0.05007* | 0.05007* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.2e-15 | -1.5e-41 |
| `em:20:110` | 2.077* | 2.077* | -1.9e-08 | 3.84e-08 / 1.97e-08 | 2.78e-06 / 4.08e-07 | 0.0000 / 0.0000 | 1.2e-15 | 0.019 |
| `em:20:27.5` | 2.46* | 2.46* | +2.7e-06 | 2.71e-06 / 5.81e-07 | 0.00157 / 0.00104 | 0.0000 / 0.0000 | 4.7e-15 | 0.015 |
| `ep:0.05:110` | 5.004* | 5.004* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.2e-15 | 9.6e-09 |
| `ep:0.05:27.5` | 4.998* | 4.998* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 4.5e-15 | 9.5e-09 |
| `mov:.01:0` | 0.1943* | 0.1943* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.4e-15 | 0.05 |
| `mov:0:-0.001` | 0.2003* | 0.2003* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.4e-15 | 0.05 |
| `mov:0:-10` | 0.2233* | 0.2233* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.3e-15 | 0.05 |
| `rest:.8:110:1` | 2.287e-06* | 2.287e-06* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 2.4e-15 | 0.05 |
| `rest:.9:200:4` | 3.469e-06* | 3.469e-06* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 2.8e-15 | 0.026 |
| `rest:.8:200:2` | 2.037e-06* | 2.037e-06* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 2.4e-15 | 0.05 |
| `dr:.8:0.1:110:21` | 0.0006602* | 0.0006602* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.4e-15 | 0.05 |
| `dr:.9:0.02:110:22` | 0.0001925* | 0.0001925* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.5e-15 | 0.026 |
| `dr:.9:0.1:110:23` | 0.0009595* | 0.0009595* | +0 | 0 / 0 | 0 / 0 | 0.0000 / 0.0000 | 1.3e-15 | 0.026 |

\* against the start (348 K), as in the saved records.
