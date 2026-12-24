# vic484: energy-remainder check (Jupiter design thread, 2026-12-24)

Diagnostic build: local tree = `ebd8d2ac` (main after #480) + merge of `c30dc092` (#456 head) + the `src/` files of `cf74dee4` (#488 round-2 clamp), with the patch in `gw_diag_on_ebd8d2ac_plus_456_plus_cf74dee4.patch` on top (dumps only, guarded by `SNAPY_GW_DUMP`; never pushed as code). CUDA L40S, FP64, filter off, fixed dt.

- `off_terms_s10.md`, `off_terms_s412.md`: per-stage tables for column (block 2, k 9, j 43), levels 55-60: remainder = change - W(du0 + corr) - RK average, against W * internal_energy_offset(du_explicit) as `_solve_increment` removes it before the solve (hydro.cpp `du[IPR].sub_(peos->internal_energy_offset(du))`).
- `analyze_off.py`: the script (flux dumps from jv456.py `--dump-flux-cycles`, offset dumps from the patch).
