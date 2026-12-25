# Jupiter sawtooth: step-1 splits with the species offset, the three-way clamp split, cycles 75/76 and the stage-input swap (2026-12-24)

Diagnostic tree and package as in `../README.md` (`ebd8d2ac` + `c30dc092` + the `src/` files of `cf74dee4`, plus the dump patch; round-2 clamp). State: the 412 s filter-off step-20 state (cycle 120) for the 412/550 s steps, column (block 2, k 9, j 43); the f15 rerun saves (cycle-74 and cycle-75 states) for cycles 75 and 76 at 412 s filter off, column (3, 46, 40).

- `split_off_s412.md`, `split_off_s550.md`, `compare_412_550.md`: per stage and level 55-60, explicit W*du0 (+W*offset for energy), solve W*corr, stage change, residual (closes to 5e-10); `analyze_split_off.py`, `compare_split.py`.
- `clamp_s412.md`, `clamp_s550.md`, `clamp_c75.md`, `clamp_c76.md`: the three-way split of the solve's density column (requested transfer, clamped dry transfer, clamp part, whether the clamp acted; the solve's booked clamp work for the energy row); `analyze_clamp.py`.
- `split_off_c75.md`, `split_off_c76.md`, `compare_c75_c76.md`: cycles 75 and 76.
- `swap/`: `swap_stages.py` runs stage 0 at dt0 and stages 1-2 at dt12 (`run_swap.sh`: 412/412, 550/550, 412/550, 550/412), net change per stage and the whole step.

Correction (23:16Z): the first clamp tables took the donor dry fraction from the hydro_w saved with the dump, which at the last stage is post-saturation; with the dry fraction from the conserved state entering each stage the request equals the applied transfer to 3e-16 at every face and stage of all four steps: the clamp never acted. The tables here are the corrected ones.

Wording (Xi 1798153360): at stage 0 of the 412/550 s steps the piece that grows faster than dt at level 57 is the energy net (x1.67 against the dt ratio 1.335); the density net at 57 shrinks (x0.55), at 58 it is x1.06. The density rows of every split table are the DRY density (u[IDN]); the energy row is the total energy with the species offset counted.

Added 23:45Z: `species_*.md` (species-cut check from the full-row dumps, `analyze_species_cut.py`, `run_gw_full.sh`: no species cut at the step-20 state; at cycle 76 the pass-3b species availability cut acts on H2O and NH3(s) at the 57/58 face, 0.8-2 % at stage 0, 3-15 % at stage 1, 33-73 % at stage 2) and `split_off_c76_{250,300,412,501}.md` (the cycle-76 dt ladder: whole-step density change at 57 = +0.0249, +0.0378, +0.136, +0.180).

Added 01:24Z 12-25: `split_off_c76_250b.md` (the second 250 s step from the end of the first 250 s step of cycle 76; two 250 s steps change level 57 by +0.022 against +0.180 for one 501 s step).

Added 01:49Z 12-25: `split_off_c76_350.md` (the 350 s step: +0.0609 at 57) and `cut_dt_c76.md` / `analyze_cut_dt.py` (stage-2 species cut at the 57/58 face per dt with the dry transfer over the donor dry mass and the density change at 57 per stage).
