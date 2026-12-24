# Split settling on Jupiter: #456 ColumnSettling against native settling (design round, Xi 1798130823 / 1798131015 / 1798133516 / 1798134046 / 1798134199 / 1798134395)

## Setup

- Checkpoint `state_ctl_day6.pt` (six-day Jupiter control from the sound-wave round, 1257 steps at dt 412 s, native settling on). Deck `examples/jupiter_gcm.yaml` at main `ebd8d2ac` (six-panel C48, 100 levels, dz 3000 m, constant fall speed 2 m/s for H2O(l,p), NH3(s,p), NH4SH(s,p)), rk3, 3-D column solve (implicit-scheme 9), FP64, eager, one L40S, one simulated day per arm, card empty before and after every run (occupancy logged in `logs_run_456b.log`).
- Reactions ON in every arm (`kintera.KineticsOptions.from_yaml` on the deck; nucleation, coagulation A = 0.01 to precipitate, evaporation): the day-6 state carries zero precipitate and with kinetics off none forms, so a settling test on it would be empty. The step-1 arms of `figs/jupiter_vstep` were kinetics off.
- Build: main `ebd8d2ac` + #456 `c30dc092` merged locally (`dev/snapy-main456`, commit b0b61cd4, not pushed), CUDA, NETCDF off. Build check (`buildcheck/`): three settling-off steps without the operator on the merged build and on plain main are bitwise identical in all 12 tensors (hydro_u, hydro_w x 6 blocks), max |diff| 0.
- Arms: `native_ctl045` (deck as is, cfl 0.45, filter off, 412 s control); `native_f15` (native settling, filter cfl 1.5, advection_cfl 1); `noop` (sedimentation section removed, filter cfl 1.5, advection_cfl 1, no operator: cost and step baseline); `substep` and `semilag` (same deck as noop, #456 `ColumnSettling` per block and species after each accepted step with `bottom="closed"`, speed 2.0, cfl 0.9 for substep, then `exchange_ghost_zones` and U->W). Driver `jv456.py`.
- Bottom fallout: native settling seals the faces at and below il (`sed_hydro_impl.h:118-131`) so nothing crosses the bottom face; the operator runs with the bottom closed too. The table therefore reports the mass gained in the lowest active layer (bottom-layer gain). It is ~1e-90 kg in every arm: the precipitate evaporates long before reaching the floor (peaks at 180-280 km above it), so the per-layer profiles are the comparison, as Xi asked.
- Clamp: the operator refuses any negative condensate density (`sedimentation.py:149`, strict `< 0`). With the reactions on the hydro step leaves subnormal negatives (-5e-323 to -5e-322 kg/m^3) in a few cells; the driver clamps them to zero before each operator call and logs the clamped mass. Check against Xi's limit (1e-12 of the cell's total density): the most negative value is 4.5e-322 against a smallest total density of 6.7e-2 kg/m^3 anywhere in the domain, ratio 7e-321, so every clamped value is roundoff. Note to Yichen on #456: issuecomment-8041436417.
- Energy total includes rho g z (cell centres). Column precipitate totals are the net of production and evaporation (the hydro step does not log them separately).

## Table (one simulated day each, CUDA FP64, reactions on, card empty before/after each run)

| arm | steps | retries | dt median (min-max) s | binds x1 / other | wall s/simday | s/step (hydro+op) | op s/simday | op s/step | op share | nsub tot/max | dmass_rel | denergy_rel | clamped mass kg (H2O/NH3/NH4SH) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native_ctl045 | 211 | 0 | 411 (71-412) | 0 / 211 | 223.9 (1.00 day) | 1.06 | 0.0 | 0.000 | 0.0% | 0/0 | 3.1e-16 | 1.9e-06 | 0.0e+00/0.0e+00/0.0e+00 |
| native_f15 | 181 | 1 | 472 (61-610) | 0 / 181 | 223.2 (1.00 day) | 1.23 | 0.0 | 0.000 | 0.0% | 0/0 | 3.1e-16 | 2.0e-06 | 0.0e+00/0.0e+00/0.0e+00 |
| noop | 64 | 0 | 1372 (1277-1373) | 29 / 35 | 76.2 (1.00 day) | 1.19 | 0.0 | 0.000 | 0.0% | 0/0 | 1.5e-16 | 2.8e-09 | 0.0e+00/0.0e+00/0.0e+00 |
| substep | 100 | 44 | 991 (131-1373) | 39 / 61 | 174.7 (1.00 day) | 1.75 | 3.5 | 0.035 | 2.0% | 127/2 | 0.0e+00 | 2.0e-06 | 1.1e-305/5.7e-305/3.0e-304 |
| semilag | 89 | 61 | 686 (87-1373) | 29 / 60 | 225.7 (0.81 day) | 2.05 | 4.5 | 0.041 | 2.0% | 0/0 | 0.0e+00 | 1.7e-06 | 9.6e-305/3.5e-304/1.4e-303 |

## Column totals at day end (kg; precipitate = net of production and evaporation; bottom = lowest active layer, closed bottom in all arms)

| arm | t_end | col H2O(l,p) | col NH3(s,p) | col NH4SH(s,p) | bottom-layer H2O(l,p) | bottom-layer NH3(s,p) | bottom-layer NH4SH(s,p) | col H2O(l) | col NH3(s) | col NH4SH(s) | max|u1| end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| native_ctl045 | 86400 | 3.107e+18 | 1.139e+16 | 9.137e+15 | 9.41e-91 | 2.69e-167 | 2.40e-157 | 4.183e+16 | 2.924e+14 | 1.984e+14 | 2.66 |
| native_f15 | 86400 | 3.218e+18 | 1.172e+16 | 9.584e+15 | 3.49e-90 | 3.82e-166 | 2.62e-156 | 4.117e+16 | 3.024e+14 | 2.045e+14 | 2.97 |
| noop | 86400 | 4.527e+19 | 2.851e+17 | 1.340e+17 | 1.30e-158 | 1.15e-226 | 6.64e-213 | 1.820e+16 | 1.700e+14 | 7.082e+13 | 1.98 |
| substep | 86400 | 3.077e+18 | 1.101e+16 | 9.097e+15 | 2.25e-85 | 3.17e-175 | 7.60e-155 | 3.556e+16 | 3.276e+14 | 2.221e+14 | 2.96 |
| semilag | 69829 | 4.508e+18 | 1.472e+16 | 1.141e+16 | 2.37e-95 | 1.20e-183 | 1.48e-168 | 4.155e+16 | 3.464e+14 | 2.438e+14 | 3.03 |

## Per-layer precipitate mass at day end (profiles.json; level 0 = bottom, dz 3000 m)


### H2O(l,p)
| arm | total kg | peak level (height above floor, km) | peak kg | levels holding 90% (lo-hi) | rel L1 vs native_f15 | same, profile shifted up one level | rel L1 vs native_ctl045 |
|---|---|---|---|---|---|---|---|
| native_ctl045 | 3.107e+18 | 60 (182) | 5.09e+17 | 57-66 | 0.14 | 0.20 | 0.00 |
| native_f15 | 3.218e+18 | 60 (182) | 5.34e+17 | 57-66 | 0.00 | 0.33 | 0.14 |
| noop | 4.527e+19 | 69 (208) | 2.14e+18 | 63-90 | 14.38 | 14.45 | 14.94 |
| substep | 3.077e+18 | 60 (182) | 5.30e+17 | 56-65 | 0.17 | 0.16 | 0.05 |
| semilag | 4.508e+18 | 59 (178) | 6.57e+17 | 56-65 | 0.40 | 0.40 | 0.45 |
substep vs semi-lagrangian rel L1 (semilag at its abort time, so not like-for-like): 0.47

### NH3(s,p)
| arm | total kg | peak level (height above floor, km) | peak kg | levels holding 90% (lo-hi) | rel L1 vs native_f15 | same, profile shifted up one level | rel L1 vs native_ctl045 |
|---|---|---|---|---|---|---|---|
| native_ctl045 | 1.139e+16 | 91 (274) | 4.70e+15 | 90-93 | 0.04 | 0.79 | 0.00 |
| native_f15 | 1.172e+16 | 91 (274) | 4.86e+15 | 90-93 | 0.00 | 0.83 | 0.04 |
| noop | 2.851e+17 | 94 (284) | 4.22e+16 | 93-99 | 24.39 | 22.32 | 25.12 |
| substep | 1.101e+16 | 90 (272) | 3.98e+15 | 89-92 | 0.51 | 0.32 | 0.48 |
| semilag | 1.472e+16 | 90 (272) | 5.14e+15 | 89-92 | 0.60 | 0.28 | 0.57 |
substep vs semi-lagrangian rel L1 (semilag at its abort time, so not like-for-like): 0.34

### NH4SH(s,p)
| arm | total kg | peak level (height above floor, km) | peak kg | levels holding 90% (lo-hi) | rel L1 vs native_f15 | same, profile shifted up one level | rel L1 vs native_ctl045 |
|---|---|---|---|---|---|---|---|
| native_ctl045 | 9.137e+15 | 79 (238) | 3.76e+15 | 78-81 | 0.05 | 0.77 | 0.00 |
| native_f15 | 9.584e+15 | 79 (238) | 3.93e+15 | 78-81 | 0.00 | 0.82 | 0.05 |
| noop | 1.340e+17 | 82 (248) | 1.07e+16 | 80-96 | 14.13 | 14.26 | 14.84 |
| substep | 9.097e+15 | 78 (236) | 3.31e+15 | 77-80 | 0.57 | 0.25 | 0.55 |
| semilag | 1.141e+16 | 78 (236) | 4.14e+15 | 77-80 | 0.59 | 0.27 | 0.57 |
substep vs semi-lagrangian rel L1 (semilag at its abort time, so not like-for-like): 0.26

## native_f15 cost without the rejected attempt: wall(cycle 81) - wall(cycle 80) = 2.46 s against 1.23 s for cycle 80 alone; rejected attempt ~ 1.23 s; day cost 223.2 s with it, 221.9 s without (chain-2 timing; chain-1 clean timing 222.6 s).

## Retries (cycle, simulated time s, dt tried s) and causes latched (one warning line per block per rejection)

- native_ctl045: 0 retries
- native_f15: 1 retries; first at cycle 81 t=42576 dt=512; last cycle 81; causes {'clamp': 6}
    cycle 81 t=42576 dt=512
- noop: 0 retries
- substep: 44 retries; first at cycle 26 t=34269 dt=1371; last cycle 87; causes {'clamp': 192, 'clamp limiter': 60, 'floor clamp limiter saturation': 6, 'clamp limiter saturation': 6}
- semilag: 61 retries; first at cycle 12 t=15059 dt=1373; last cycle 90; causes {'clamp': 282, 'clamp limiter': 54, 'floor clamp limiter saturation': 6, 'clamp limiter saturation': 18}

## Clamp check (operator arms): minimum precipitate density seen before each operator call, vs 1e-12 of the smallest total density in the domain

- substep: most negative density over the run -4.545e-322 kg/m^3; smallest total density anywhere at day end 6.671e-02 (hydro_w rho min 6.671e-02); ratio 6.8e-321 (threshold 1e-12); steps with any negative 11/100; clamped mass {'H2O(l,p)': 1.0780946466006149e-305, 'NH3(s,p)': 5.678414650365721e-305, 'NH4SH(s,p)': 3.0368750006472836e-304}
- semilag: most negative density over the run -4.447e-322 kg/m^3; smallest total density anywhere at day end 6.661e-02 (hydro_w rho min 6.661e-02); ratio 6.7e-321 (threshold 1e-12); steps with any negative 25/89; clamped mass {'H2O(l,p)': 9.592466019722485e-305, 'NH3(s,p)': 3.5220815006916513e-304, 'NH4SH(s,p)': 1.3869802553355242e-303}

## Step sizes with reactions on vs the kinetics-off clean run (settling off, advection_cfl 1)

- kinetics off: 65 steps, x1 binds 29, min dt 1136; reactions on (noop): 64 steps, x1 binds 29, min dt 1277 (cycle 15); max |dt difference| over the first 64 steps 190 s
## Clamp diagnosis (cycle 81 of native_f15; cycle 26 of substep; #484 accounting)

Instrumented local build (`dev/snapy-main456` commits 754d8df3 + c0b052a7, never pushed; patch in `vic_clamp_diag.patch`): pass 3a of `vic_redistribute_impl.h` prints, whenever the dry-gas clamp acts, the requested transfer, the raw availability of the upper cell, the inflow it would receive from the face above (already known from pass 2) and the would-be end-of-stage dry mass of both cells. Runs in `runs_diag81/` (`run_diag81.sh`, driver options `--skip-op-cycles`, `--dump-op-cycles`, `--dump-stages`, `--diag-argmax`); `analyze_diag81.py` parses the lines and locates the column by matching the printed bottom densities against the dumped stage inputs.

| run | from | steps | retries | clamp events | would-be upper-cell mass (false rejection if > 0) |
|---|---|---|---|---|---|
| f15_c78_on | native_f15 state at cycle 78, reactions on | 5 | 1 (cycle 81, 512 s) | 1 | +109.5 % of start (explicit update alone -69 %, send-down 4.9e15 clamped to 0, inflow from above 2.4e16): FALSE per #484 |
| f15_c78_off | same state, reactions off | 5 | 0 | 0 | - |
| sub_c23_on | substep state at cycle 23, operator + reactions | 5 | 3 (cycles 26, 28, 28) | 4 | +96 to +98 %: all FALSE per #484 |
| sub_c23_skip25 | same, operator skipped for the call before the rejected step | 5 | 3 | 10 | first +97 % (false); later halved attempts include real emptyings (-50 %, -161 %, -223 %) and a 510 m/s excursion |
| sub_c23_skip26 | same, operator skipped for the rejected step | 5 | 2 | 4 | all false (+96 to +98 %) |
| sub_c23_off | same, operator on, reactions off | 5 | 0 | 0 | - |
| sub_c23_noop | same state, NO operator, reactions on | 5 | 6 | 172 | 2504 m/s excursion in a rejected attempt |

- Cycle 81 column = block 3, k 46, j 40, levels 56/57; it is also the column of the |u1| peak (4.86 m/s at level 57 in the rejected attempt, 3.90 at level 58 after the halved step, then 3.19, 2.03). At the step input level 57 is a cold dense cell (rho 0.999 between 0.927 and 0.847 kg/m^3, p/rho 9 % below its neighbours); the explicit stage gives +8.2 m/s below it and -3.3 above. With the reactions off the same column swings to 6.5-7.5 m/s without any clamp.
- Cycle 26 column = block 1, k 4, j 44, levels 58/59 = the |u1| peak column (3.66 m/s in the rejected attempt). Around the operator calls (cycles 24-26, levels 55-61): p changes <= 2e-4 relative, u1 <= 0.01 m/s, rho_tot up to +1.1 % where condensate lands, p/rho about -1 % there. No pressure jump.
- Conclusion: the single operator call is not the trigger; the reactions are necessary; the first rejections are #484 false rejections; the underlying state is evaporating settled precipitate forming cold dense cells over lighter air, which the 1372 s step handles badly (the 412 s control never rejects, the 508 s native arm once).

## Per-layer precipitate at t = 69829 s (0.808 day, the semi-Lagrangian abort time), all five arms


### H2O(l,p)
| arm | t_end | total kg | peak level | levels holding 90% | rel L1 vs native_f15 | shifted up one level | rel L1 vs substep |
|---|---|---|---|---|---|---|---|
| native_ctl045 | 69829 | 4.125e+18 | 59 | 56-65 | 0.14 | 0.15 | 0.08 |
| native_f15 | 69829 | 4.422e+18 | 60 | 56-66 | 0.00 | 0.29 | 0.11 |
| noop | 69829 | 4.530e+19 | 69 | 63-90 | 10.62 | 10.70 | 10.82 |
| substep | 69829 | 4.369e+18 | 59 | 56-65 | 0.11 | 0.18 | 0.00 |
| semilag | 69829 | 4.508e+18 | 59 | 56-65 | 0.17 | 0.13 | 0.06 |

### NH3(s,p)
| arm | t_end | total kg | peak level | levels holding 90% | rel L1 vs native_f15 | shifted up one level | rel L1 vs substep |
|---|---|---|---|---|---|---|---|
| native_ctl045 | 69829 | 1.352e+16 | 91 | 90-93 | 0.05 | 0.77 | 0.30 |
| native_f15 | 69829 | 1.404e+16 | 91 | 90-93 | 0.00 | 0.82 | 0.36 |
| noop | 69829 | 2.860e+17 | 94 | 93-99 | 20.44 | 18.77 | 21.52 |
| substep | 69829 | 1.343e+16 | 91 | 89-93 | 0.34 | 0.48 | 0.00 |
| semilag | 69829 | 1.472e+16 | 90 | 89-92 | 0.56 | 0.27 | 0.23 |

### NH4SH(s,p)
| arm | t_end | total kg | peak level | levels holding 90% | rel L1 vs native_f15 | shifted up one level | rel L1 vs substep |
|---|---|---|---|---|---|---|---|
| native_ctl045 | 69829 | 1.003e+16 | 79 | 78-81 | 0.07 | 0.76 | 0.31 |
| native_f15 | 69829 | 1.082e+16 | 79 | 78-81 | 0.00 | 0.83 | 0.38 |
| noop | 69829 | 1.344e+17 | 82 | 80-96 | 12.56 | 12.72 | 13.32 |
| substep | 69829 | 1.034e+16 | 79 | 77-80 | 0.36 | 0.47 | 0.00 |
| semilag | 69829 | 1.141e+16 | 78 | 77-80 | 0.58 | 0.25 | 0.23 |

Semi-Lagrangian day cost: not available (aborted at the retry limit at t = 69829 s; 182.4 s wall to that point, 61 retries).

## Not run

Bottom outflow (`bottom="outflow"`), multi-process, FP32 or the perturbation form, production length, the operator inside cuda-graph, settling Courant numbers above 1 (2 m/s x 1372 s is 0.91 of a layer; substep took 2 substeps on the 1372 s steps and 1 on the halved ones).
