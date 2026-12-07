#!/usr/bin/env python3
"""Summarise substep-probe rank files: slowest rank per quantity and the
ice-giant speed-up of draft r2 section 7.2 from those times.
Usage: python -I probe_summary.py <output dir with rank-*.json> [rho M n_per_dt]"""
import glob, json, math, os, sys

d = sys.argv[1]
rho = float(sys.argv[2]) if len(sys.argv) > 2 else 4.4
M = float(sys.argv[3]) if len(sys.argv) > 3 else 0.29
n = int(sys.argv[4]) if len(sys.argv) > 4 else 11
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "rank-*.json")))]
if not rows:
    sys.exit("no rank-*.json in " + d)
if rows[0].get("probe") == "bare_exchange":  # --bare-exchange: the halo exchange alone, eager and captured
    print(f"{len(rows)} ranks; bare exchange; nghost {rows[0].get('nghost')}; local blocks {rows[0].get('local_blocks')}; samples {rows[0].get('samples')}")
    print("rank        eager     captured  capture status")
    for r in rows:
        cap = r["bare_exchange_captured_seconds"]
        cap = f"{cap*1e3:9.3f}ms" if cap >= 0 else "       n/a"
        print(f"{r['rank']:4d}  {r['bare_exchange_eager_seconds']*1e3:9.3f}ms  {cap}  {r['capture_status']}")
    worst_e = max(r["bare_exchange_eager_seconds"] for r in rows)
    caps = [r["bare_exchange_captured_seconds"] for r in rows if r["bare_exchange_captured_seconds"] >= 0]
    worst_c = f"{max(caps)*1e3:.3f} ms over {len(caps)} ranks" if caps else "n/a"
    print(f"slowest rank: eager {worst_e*1e3:.3f} ms, captured {worst_c}; reopen threshold (Xi) 0.5 ms per rank")
    sys.exit()
keys = ("control_stage_seconds", "substep_build_seconds", "substep_seconds", "substep_exchange_seconds", "halfstep_seconds")
print(f"{len(rows)} ranks; exchanges per substep: {rows[0].get('exchanges_per_substep', 1)}; local blocks: {rows[0].get('local_blocks')}")
print("rank  " + "  ".join(f"{k[:-8]:>22s}" for k in keys))
for r in rows:
    print(f"{r['rank']:4d}  " + "  ".join(f"{r[k]*1e3:20.3f}ms" for k in keys))
worst = {k: max(r[k] for r in rows) for k in keys}
print("max   " + "  ".join(f"{worst[k]*1e3:20.3f}ms" for k in keys))
T_stage, T_once, T_sub = worst["control_stage_seconds"], worst["substep_build_seconds"], worst["substep_seconds"]
# rk3s4 restart form: stage lengths dt/2, dt, dt/2, dt; n_i = ceil(n c_i) substeps per stage
subs = sum(math.ceil(n * c) for c in (0.5, 1.0, 0.5, 1.0))
S = 4 * rho * T_stage / (4 * T_stage + 4 * T_once + subs * T_sub)
budget = (2 * rho * T_stage - 4 * T_stage - 4 * T_once) / subs
print(f"S(rho={rho}, M={M}, n={n}, {subs} substeps/step) from slowest-rank times = {S:.2f}; T_sub for S = 2: {budget*1e3:.1f} ms (measured {T_sub*1e3:.1f} ms)")
