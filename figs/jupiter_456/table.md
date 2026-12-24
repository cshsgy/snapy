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