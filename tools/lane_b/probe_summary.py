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
if rows[0].get("probe") in ("variant_b", "fb"):  # round 3 step 0 (b); fb = the split-explicit FB substep (item 3)
    ms = lambda v: f"{v*1e3:8.3f}" if v is not None and v >= 0 else "     n/a"
    print(f"{len(rows)} ranks; {'FB' if rows[0].get('probe') == 'fb' else 'variant B'} probe; nghost {rows[0].get('nghost')}; local blocks {rows[0].get('local_blocks')}; samples {rows[0].get('samples')}; times in ms")
    print("rank  T_stage  T_once  compute  ex_eager  ex_capt  T_sub 2ex(gating)  T_sub 1ex  T_sub 2ex eager  mode      bound n11  bound n12  capture status")
    for r in rows:
        print(f"{r['rank']:4d} {ms(r['control_stage_seconds'])} {ms(r['b_build_seconds'])} {ms(r['b_compute_seconds'])}  {ms(r['exchange_eager_seconds'])} {ms(r['exchange_captured_seconds'])}  {ms(r['b_substep_2x_seconds'])}           {ms(r['b_substep_1x_seconds'])}  {ms(r['b_substep_2x_eager_seconds'])}         {r['substep_exchange_mode']:8s}  {ms(r['bound_n11_seconds'])}  {ms(r['bound_n12_seconds'])}  {r['capture_status']} (max|diff| {r['captured_max_diff']})")
    if rows[0].get("probe") == "fb":
        print("FB rows (ms; the captured arithmetic is what the gate runs): rank  compute_capt  1ex/substep capt  1ex/substep eager  1ex/2substeps capt (per substep)  1ex/2substeps eager (per substep)  arith capture  half valid")
        for r in rows:
            h = r.get("half_valid", False)
            print(f"{r['rank']:4d}  {ms(r.get('fb_compute_captured_seconds', -1))}  {ms(r.get('fb_substep_1x_captured_seconds', -1))}  {ms(r['b_substep_1x_seconds'])}  "
                  f"{ms(r.get('fb_two_substeps_1x_captured_seconds', -1) / 2 if h else -1)}  {ms(r.get('fb_two_substeps_1x_seconds', -1) / 2 if h else -1)}  "
                  f"{r.get('arith_capture_status')} (max|diff| {r.get('arith_max_diff')})  {h}")
        # the slowest rank is picked per row (the two rows can peak on different ranks)
        slow1 = max(rows, key=lambda r: r.get("fb_substep_1x_captured_seconds", -1))
        slow2 = max(rows, key=lambda r: r.get("fb_two_substeps_1x_captured_seconds", -1))
        print(f"slowest rank {slow1['rank']}: FB 1 exchange per substep, captured arithmetic + captured exchange: {slow1.get('fb_substep_1x_captured_seconds', -1)*1e3:.3f} ms"
              + (f"; slowest rank {slow2['rank']}: 1 exchange per 2 substeps: {slow2.get('fb_two_substeps_1x_captured_seconds', -1)*1e3/2:.3f} ms per substep" if slow2.get("half_valid") else "; two substeps per exchange needs nghost >= 4 (n/a on this deck)"))
    slow = max(rows, key=lambda r: r["b_substep_2x_seconds"])
    print(f"slowest rank {slow['rank']}: T_sub (2 exchanges, {slow['substep_exchange_mode']}) {slow['b_substep_2x_seconds']*1e3:.3f} ms vs bound 4(3.0 T_stage/1.5 - T_stage - T_once)/(3 n) from the same rank: "
          f"n 11 {slow['bound_n11_seconds']*1e3:.3f} ms (T_once 0.4 ms: {slow['bound_n11_tonce_0p4ms_seconds']*1e3:.3f}), n 12 {slow['bound_n12_seconds']*1e3:.3f} ms -> "
          f"{'PASS' if slow['b_substep_2x_seconds'] <= slow['bound_n11_seconds'] else 'FAIL'} at n 11; one-exchange variant {slow['b_substep_1x_seconds']*1e3:.3f} ms (non-gating)")
    sys.exit()
if rows[0].get("probe") == "bare_exchange":  # --bare-exchange: the halo exchange alone, eager and captured
    print(f"{len(rows)} ranks; bare exchange; nghost {rows[0].get('nghost')}; local blocks {rows[0].get('local_blocks')}; samples {rows[0].get('samples')}")
    print("rank        eager     captured  capture status")
    for r in rows:
        cap = r["bare_exchange_captured_seconds"]
        cap = f"{cap*1e3:9.3f}ms" if cap >= 0 else "       n/a"
        print(f"{r['rank']:4d}  {r['bare_exchange_eager_seconds']*1e3:9.3f}ms  {cap}  {r['capture_status']}")
    if rows[0].get("split_status", "off") != "off":
        ms = lambda v: f"{v*1e3:8.3f}ms" if v >= 0 else "      n/a"
        print("rank  eager pack  transfer    unpack       sum  | capt pack  host xfer  capt unpack   sum  status")
        for r in rows:
            e = (r["split_pack_seconds"], r["split_transfer_seconds"], r["split_unpack_seconds"])
            c = (r["captured_pack_seconds"], r["host_transfer_seconds"], r["captured_unpack_seconds"])
            esum = sum(e) if min(e) >= 0 else -1
            csum = sum(c) if min(c) >= 0 else -1
            print(f"{r['rank']:4d}  {ms(e[0])} {ms(e[1])} {ms(e[2])} {ms(esum)}  | {ms(c[0])} {ms(c[1])} {ms(c[2])} {ms(csum)}  {r['split_status']} / {r['split_capture_status']}")
        xfer = [r["host_transfer_seconds"] for r in rows if r["host_transfer_seconds"] >= 0]
        exfer = [r["split_transfer_seconds"] for r in rows if r["split_transfer_seconds"] >= 0]
        if exfer:
            print(f"slowest rank eager transfer {max(exfer)*1e3:.3f} ms")
        if xfer:
            print(f"slowest rank host transfer (captured split) {max(xfer)*1e3:.3f} ms; Xi's rule: above 0.5 ms the reopen condition cannot be met without a new transport")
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
