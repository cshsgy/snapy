# Vertical step limits on Jupiter after #480: step 1 measurements (Xi 1798127464)

## Setup

- **Checkpoint, used as it is:** `aam/soundwave/x5trial/state_ctl_day6.pt` (sha256 prefix 89c55fd9), the six-day developed state of the Jupiter control from the sound-wave round (12-21 01:06Z; 1257 steps at dt 412 s, cfl 0.45, filter off, native settling on). It holds `hydro_w` of the six panels; the driver loads it in place of the initial column.
- **Deck:** `examples/jupiter_gcm.yaml` on main (six-panel gnomonic C48, 100 levels, dz 3000 m, ideal-moist, g = -22, native sedimentation with constant fall speed -2 m/s for H2O(l,p), NH3(s,p), NH4SH(s,p)); rk3, implicit-scheme 9 (3-D column solve), eager, FP64, one process with six blocks, kinetics off (as in the Stage 1 chain; the EOS saturation adjustment still runs), no outputs, one simulated day from the checkpoint.
- **Build:** snapy main `ebd8d2ace2e3d9afddd029eb5d687599b48416ba` (v3.2.14, #480 merged), CUDA sm_89, Release, NetCDF/UCX off, kintera 2.7.8, torch 2.10.0+cu128, one NVIDIA L40S. Driver `examples/jvstep.cpp` = my Stage 1 driver with the branch-only positivity-census hooks removed; it prints every step the four candidate bounds (`dt_x1`, `dt_x2`, `dt_x3`, `dt_settle`) and which one is the minimum.
- **Arms:** `ctl045` (cfl 0.45, filter off, as the control); `f15_sedon_adv{1,1.25,1.5,2}` (acoustic filter on, cfl 1.5, native settling on, `integration/implicit-advection-cfl` = 1, 1.25, 1.5, 2); `f15_sedoff_adv{1,1.25,1.5,2}` (same with the `sedimentation` section removed, so the particles are carried by the wind only).

## The bounds, as the code computes them (`src/hydro/hydro.cpp`, main)

- Acoustic, horizontal (x2, x3): `dt = cfl x width / (|v| + c_s)` (lines 420-430 with the column solve in x1 only... both horizontal directions explicit) -> 412 s at cfl 0.45, 1372 s at cfl 1.5 on this deck.
- Vertical advection with the column solve on in x1 (line 413, `adv = cfl / advection_cfl`): `dt_x1 = width1 x advection_cfl / |u1|`; max|u1| is 1.9-2.2 m/s in this state, so 1330-1680 s at advection_cfl 1.
- Settling cap with the filter on and native settling (lines 489-497): `source_dt = min over cells of width1 / (|u1| + v_sed) x base/cfl` with base 0.7 in 3-D, and the block then multiplies by cfl, so the step is **0.7 x the particle crossing time** = 0.7 x 3000 / (|u1| + 2) = 480-545 s here. Without the filter (`ctl045`) this cap is not applied (`dt_settle = inf`).

## Results (one simulated day each, no retries in any arm)

| arm | steps | dt median (min-max) s | binding term, steps | dt_x1 / dt_x2 / dt_x3 / dt_settle medians | max|u1| end | wall s per simulated day |
|---|---|---|---|---|---|---|
| ctl045 (cfl 0.45, filter off) | 210 | 412 (412-412) | x2: 210 | 1539 / 412 / 412 / - | 1.87 | **149.7** (card empty) |
| f15_sedon_adv1 | 170 | 508 (479-546) | settle: 170 | 1407 / 1372 / 1373 / 508 | 2.00 | **149.6** (card empty) |
| f15_sedon_adv1.25 | 170 | 508 (479-546) | settle: 170 | 1759 / 1372 / 1373 / 508 | 2.00 | shared card; identical step sequence to adv1 |
| f15_sedon_adv1.5 | 170 | 508 (479-546) | settle: 170 | 2111 / 1372 / 1373 / 508 | 2.00 | shared card; identical |
| f15_sedon_adv2 | 170 | 508 (479-546) | settle: 170 | 2814 / 1372 / 1373 / 508 | 2.00 | shared card; identical |
| f15_sedoff_adv1 | 65 | 1371 (1136-1373) | x1: 29 (cycles 0-28, 31), x2: 36 | 1393 / 1372 / 1373 / - | 1.99 | **54.9** (card empty, clean rerun; 119 on the shared card) |
| f15_sedoff_adv1.25 | 63 | 1372 (1371-1373) | x2: 63 | 1732 / 1372 / 1373 / - | 1.99 | shared card (117) |
| f15_sedoff_adv1.5 | 63 | 1372 (1371-1373) | x2: 63 | 2079 / 1372 / 1373 / - | 1.99 | shared card (119) |
| f15_sedoff_adv2 | 63 | 1372 (1371-1373) | x2: 63 | 2772 / 1372 / 1373 / - | 1.99 | **53.7** (card empty, clean rerun; 117 on the shared card) |

"Shared card": another GPU job (not mine) was on the L40S during the run, so the wall time is not a clean measurement; the step sequence and the binding terms do not depend on it.

**Clean-card rerun (17:25-17:26Z 12-24, `run_jv_clean.sh`, `runs_clean/`):** `f15_sedoff_adv1` and `f15_sedoff_adv2` were rerun with no other process on the card before or after each run (occupancy logged in `logs_run_jv_clean.log`). Every DIAG line (cycle, dt, binding term, block/cell, the four bounds) is identical to the shared-card run, 65/65 and 63/63 steps. Wall per simulated day: **54.9 s** (adv1, 65 steps, 0.85 s/step) and **53.7 s** (adv2, 63 steps, 0.85 s/step), against 149.7 s for the control (210 steps, 0.71 s/step) and 149.6 s for the native-settling filter arm (170 steps, 0.88 s/step). The shared-card figures (117-119 s) were about 2.2x too high. The 1.25/1.5 arms were not rerun: their step sequence is identical to adv2.

## Reading

1. **Settling on, filter at cfl 1.5: the settling cap binds every step**, at 480-545 s (0.7 x crossing time). The acoustic bound (1372 s) and the vertical advection bound (1330-1680 s at advection_cfl 1) are two and a half times larger. Raising `implicit-advection-cfl` to 1.25, 1.5 or 2 changes nothing: the four arms produce the identical step sequence (mean dt 508.8 s, 170 steps). Last step that held: all of them; nothing broke, because the advection bound never became the minimum.
2. **The gain of the filter at 1.5 over the control is small while native settling is on:** the step grows from 412 s to 509 s (x1.24), and the wall time per simulated day is unchanged (149.6 vs 149.7 s) because the filtered step costs more per step (the second column solve).
   With settling out of the bound (next item) the day costs 54-55 s on a clean card, i.e. 2.7x less than either, at 0.85 s per step.
3. **Settling off: the acoustic limit of #480 binds.** At advection_cfl 1 the vertical advection bound is the minimum for the first 29 steps (dt 1136-1370 s while max|u1| is 2.2 m/s) and then the acoustic bound takes over as the wind weakens; mean dt 1345 s. From advection_cfl 1.25 upward the acoustic bound (1372 s at cfl 1.5) binds every step and the advection setting is irrelevant: the realised vertical Courant number |u1| dt/dz stays at or below 1.0 because the step cannot grow past 1372 s. No failure through advection_cfl 2 over the day; "the step it reaches" is 1372 s, set by cfl 1.5.
4. So on this deck, at the #480 limit, the vertical advection bound is not what limits the step: it is the settling cap (x2.7 below the acoustic step) and, once settling is lifted, the acoustic cfl 1.5 limit itself. Vertical advection would become the binding term only if the acoustic limit were raised above about 1.5 x 1372/1330, i.e. at cfl ~1.55 for this wind; with stronger developed winds (max|u1| 3 m/s gives 1000 s) it would bind at cfl 1.5 already.

## Not run

Production-length runs; FP32 or the perturbation form; rk3s4; kinetics on; multi-process; the filter above cfl 1.5 (refused by #480); #456's operator itself.

## Files

`decks/` (the nine decks, generated by `gen_decks.py` from `examples/jupiter_gcm.yaml` at ebd8d2ac), `runs/<arm>/run.log` (DIAG every step, MAXU, WALL, SUMMARY), `results_table.txt` (analyze_jv.py), `logs_run_jv.log` (chain markers with GPU occupancy before/after each run), `driver/jvstep.cpp` (the driver as built), scripts `run_jv.sh`, `run_jv_clean.sh`, `analyze_jv.py`, `build_main.sh`, `port_and_run.sh`, `port_fix_and_run.sh`.
