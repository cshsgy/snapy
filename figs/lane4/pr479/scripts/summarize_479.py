#!/usr/bin/env python3
"""Build summary.md for the #479 chain at caab0612 (before the fix) from results/*.json and the run logs."""
import json, os, sys, glob, re
Q = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(Q, "results")
def J(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None
def strip(d):
    if isinstance(d, dict): return {k: strip(v) for k, v in d.items() if k not in ("wall_s", "restart_file")}
    if isinstance(d, list): return [strip(x) for x in d]
    return d
out = []
P = out.append
P("# snapy #479 (lane 4, FP64 tracer register) — chain at head caab0612 (merge of main 29df4491), before the recapture fix\n")
P("Build: CPU NETCDF=ON and CUDA sm_89 (L40S), kintera 2.7.8 package. Head tree vs main differs only by the five lane-4 files. Logs: logs_run479.log, logs_main_counts.log, logs_graph_before.log, logs_graph_limon.log, logs_seam_before.log. All numbers below are read from results/*.json.\n")
# lane-4 test
P("## 1. Lane-4 test (tests/test_perturbation_tracer_register.py, CPU)\n")
for line in open(os.path.join(Q, "logs_run479.log")):
    if line.startswith("RUN test_lane4_"): P("- " + line.strip()[:230])
P("")
# gates
P("## 2. Gate arms (rule driver gates_l4_rule.py; moist = ideal-moist gate deck, dry = dry deck; N=1 and N=100)\n")
P("Settled rule: keyon32 limit k(u64 + u32·D), k = 64 (N=1) / 640 (N=100); keyon32tr32 plain k·u32; keyoff64 plain k·u64. D = max over step ends 0..N of max|ρ'|/ρ_d. Plain = the old k·u64 limit on keyon32 (information). run1==run2 compares the full JSON (wall time excluded).\n")
P("| deck | arm | device | gate 3 neg cells | N1 rule drift / limit(D0N) / headroom | N100 rule drift / limit(D0N) / headroom | D (step 0 / 0..N) | plain drift N100 / limit | verdict | run1==run2 |")
P("|---|---|---|---|---|---|---|---|---|---|")
for deck, pre in (("moist", "gates_"), ("dry", "gates_dry_")):
    for arm in ("keyoff64", "keyon32", "keyon32tr32"):
        for dev in ("cpu", "cuda"):
            tag = f"{pre}{arm}_{dev}" + ("_run1" if dev == "cuda" else "")
            g = J(tag + ".json")
            if g is None: continue
            same = "n/a"
            if dev == "cuda":
                g2 = J(f"{pre}{arm}_cuda_run2.json"); same = str(strip(g) == strip(g2)) if g2 else "missing"
            n1, n100 = g["gates"]["N1"], g["gates"]["N100"]
            D = g["rule"]["D_step0"]
            rule_ok = all(n[k] for n in (n1, n100) for k in ("rule_pass_D0N", "rule_pass_D1N", "inventory_pass")) and g["bounds"]["pass"]
            P(f"| {deck} | {arm} | {dev} | {g['bounds']['negative_cells']} | {n1['rule_cell_drift']:.3e} / {n1['rule_limit_D0N']:.3e} / {n1['rule_headroom_D0N']:.0f}x | {n100['rule_cell_drift']:.3e} / {n100['rule_limit_D0N']:.3e} / {n100['rule_headroom_D0N']:.0f}x | {D:.4f} / {n100['rule_D_0N']:.4f} | {n100['uniform_drift']:.3e} / {n100['drift_limit']:.3e} ({'pass' if n100['drift_pass'] else 'over'}) | {'PASS' if rule_ok else 'FAIL'} (rule) | {same} |")
P("")
# key-off bitwise
P("## 3. Key-off (keyoff64) head vs main, bitwise\n")
P("| check | device | head vs main |")
P("|---|---|---|")
for deck, pre in (("moist gates JSON", "gates_"), ("dry gates JSON", "gates_dry_")):
    for dev in ("cpu", "cuda"):
        h = J(f"{pre}keyoff64_{dev}" + ("_run1" if dev == "cuda" else "") + ".json"); m = J(f"{pre}keyoff64_{dev}_main.json")
        P(f"| {deck} | {dev} | {'identical' if strip(h) == strip(m) else 'DIFFERENT'} |")
for dev in ("cpu", "cuda"):
    h = J(f"bb_keyoff64_p_nb1_{dev}_479.json"); m = J(f"bb_keyoff64_p_nb1_{dev}_main29.json")
    P(f"| block-boundary JSON (nb2=1, wind +10) | {dev} | {'identical' if strip(h) == strip(m) else 'DIFFERENT'} |")
bbst = os.path.join(Q, "results", "bb_states_bitwise.txt")
if os.path.exists(bbst):
    for line in open(bbst): P(f"| block-boundary final state (.pt) | | {line.strip()} |")
P("")
# bb keyon32 nb2
P("## 4. Block-boundary keyon32 two-block spot check (CUDA, nb2=2, wind ±10 m/s) vs the #419 bundle at 138f74f9\n")
P("| wind | neg cells | N100 rule drift / limit(D0N) / headroom | pulse fraction downwind N100 | distance m | verdict | 419 N100 rule drift |")
P("|---|---|---|---|---|---|---|")
for w, tag in (("+10", "p"), ("-10", "m")):
    b = J(f"bb_keyon32_{tag}_nb2_cuda.json")
    if b is None: continue
    n = b["gates"]["N100"]
    old = None
    cand = sorted(glob.glob(os.path.join(Q, "..", "419", "results", f"keyon32_{tag}_nb2_cuda_run1.json")))
    if cand:
        o = json.load(open(cand[0])); old = o["gates"]["N100"]["rule_cell_drift"]
    P(f"| {w} | {b['bounds']['negative_cells']} | {n['rule_cell_drift']:.3e} / {n['rule_limit_D0N']:.3e} / {n['rule_headroom_D0N']:.0f}x | {n['pulse_fraction_downwind']:.4f} | {n['distance_m']:.0f} | {'PASS' if b['all_pass'] or (n['rule_pass_D0N'] and n['rule_pass_D1N'] and n['inventory_pass'] and b['bounds']['pass']) else 'FAIL'} | {old:.3e} |" if old is not None else f"| {w} | {b['bounds']['negative_cells']} | {n['rule_cell_drift']:.3e} / {n['rule_limit_D0N']:.3e} / {n['rule_headroom_D0N']:.0f}x | {n['pulse_fraction_downwind']:.4f} | {n['distance_m']:.0f} | {'PASS' if n['rule_pass_D0N'] and n['rule_pass_D1N'] and n['inventory_pass'] and b['bounds']['pass'] else 'FAIL'} | (no 419 file) |")
P("")
# rr
P("## 5. Rest and restart (rest_restart_l4.py; 100 rest steps; restart split at step 20, lockstep to step 40)\n")
P("keyoff64 rows are information only: the key-off deck has no departure form, so its total-form column is not in discrete balance (fluxes of order 1) and the rest test does not apply. ")
P("Rest modes: zero-departure = hydro departure zeroed exactly (the at-rest case the test is about); reference = initialised from reference primitives (5.6e-8 departure left, not at rest, information); formula = keyoff64 formula column (information). Rest PASS = all owned face fluxes and scalar tendency exactly 0 through 100 steps, hydro_u bits unchanged, scalar_s bits unchanged after step 1, zero tracer row exactly 0. Step 1 re-forms s from the primitive ratio once (reported).\n")
P("| arm | device | mode | max flux (mass, tracer) | tendency | hydro_u bits | s change step1 (max rel) / after | zero row | rest | restored bits (u, s) | next-step bits / dt | lockstep 20..40 (dt, state) | restart |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for arm in ("keyon32", "keyon32tr32", "keyoff64"):
    for dev in ("cpu", "cuda"):
        for mode in ("zero-departure", "reference", "formula"):
            r = J(f"rr_{arm}_{mode}_{dev}.json")
            if r is None: continue
            re_, rs = r["rest"], r["restart"]
            fl = max(re_["max_abs_mass_flux_x1"], re_["max_abs_mass_flux_x2"]); tf = max(re_["max_abs_tracer_flux_x1"], re_["max_abs_tracer_flux_x2"])
            ps = rs["post_split"]
            P(f"| {arm} | {dev} | {mode} | {fl:.1e}, {tf:.1e} | {re_['max_abs_scalar_tendency']:.1e} | {'same' if re_['hydro_u_bits_unchanged'] else 'changed'} | {re_['uniform_row_step1_change']['max_rel']:.2e} / {'same' if re_['scalar_s_bits_unchanged_after_step1'] else 'changed'} | {'exact 0' if re_['zero_row_exactly_zero_all_steps'] else 'nonzero'} | {'PASS' if re_['pass'] else 'FAIL'} | {rs['restored_hydro_u_bits']}, {rs['restored_scalar_s_bits']} | {rs['next_step_hydro_u_bits'] and rs['next_step_scalar_s_bits']} / {rs['dt_pairs_identical']} | {ps['dt_identical_every_step']}, {ps['state_bits_identical_every_step']} (to {ps['final_step']}) | {'PASS' if rs['pass'] else 'FAIL'} |")
P("")
# straka
P("## 6. Straka moving case (dry ideal-moist/HLLC 64×256, limiter off as stock, tracers profile / uniform / pulse, t = 300 s)\n")
P("Limits vs keyon64: vol-weighted rel L2 ≤ 2e-4, max|Δr| ≤ 1e-3 × initial range per tracer. keyon64 vs total64 (all-FP64 run) is reported, not scored. Negatives must be 0 on keyon32. Uniform drift scored with the settled rule and D.\n")
for dev in ("cuda", "cpu"):
    P(f"### {dev}\n")
    p = os.path.join(R, f"compare_straka_{dev}.txt")
    if os.path.exists(p):
        P("```"); P(open(p).read().strip()); P("```")
    P("| arm | steps | neg cell-stages (min s) | inventory rel change | uniform drift N1 (rule drift / limit / headroom) | N100 | D 0..100 | verdict |")
    P("|---|---|---|---|---|---|---|---|")
    for arm in ("keyon32", "keyon32tr32", "keyon64", "total64"):
        s = J(f"straka_{arm}_{dev}.json")
        if s is None: continue
        u1, u100 = s["uniform_drift"]["N1"], s["uniform_drift"]["N100"]
        P(f"| {arm} | {s['steps']} | {s['negative_cell_stages']} ({s['negative_min_s']:.1e}) | {max(abs(x) for x in s['inventory_rel_change']):.1e} | {u1['uniform_cell_drift']:.3e} / {u1['rule_limit']:.3e} / {u1['rule_headroom']:.0f}x | {u100['uniform_cell_drift']:.3e} / {u100['rule_limit']:.3e} / {u100['rule_headroom']:.0f}x | {u100['rule_D_0N']:.4f} | {'PASS' if (s['negative_cell_stages']==0 or not s['negatives_required_zero']) and s['uniform_drift_rule_pass'] else 'FAIL'}{'' if s['negatives_required_zero'] else ' (negatives not required 0)'} |")
    P("")
# graph counts
P("## 7. CUDA graph captures (MeshBlock.execution_report(), 20 steps, L40S) — head caab0612 (before fix) vs main 29df4491\n")
P("| deck | arm | limiter | head captures / replays / graphs / ms per step | main captures / replays / graphs / ms per step |")
P("|---|---|---|---|---|")
for deck in ("straka", "gate"):
    for arm in ("keyon32", "keyon32tr32", "keyon64", "keyoff64"):
        for lim in ("limoff", "limon"):
            h = J(f"graph_before_{deck}_{arm}_{lim}.json"); m = J(f"graph_main_{deck}_{arm}_{lim}.json")
            if h is None and m is None: continue
            f = lambda g: "-" if g is None else f"{g['report_end']['captures']} / {g['report_end']['replays']} / {g['report_end']['graphs']} / {g['ms_per_step_after_warmup']:.1f}"
            P(f"| {deck} | {arm} | {lim[3:]} | {f(h)} | {f(m)} |")
P("")
P("## 8. Cubed-sphere seam (six panels, 10 steps, L40S): captures and state\n")
P("Timing note: the head controls (keyon32tr32/keyon64/keyoff64) and the head keyon32 seam run were measured while the chain's other runs shared the host; the main rows ran on an idle GPU. Counts are the comparison; ms/step is indicative.\n")
P("| arm | head captures / replays / graphs / ms per step | main | head vs main state (6 panels, hydro_u + scalar_s + hydro_u_total) |")
P("|---|---|---|---|")
for arm in ("keyon32", "keyon32tr32", "keyon64", "keyoff64"):
    h = J(f"seam_before_{arm}.json"); m = J(f"seam_main_{arm}.json")
    f = lambda g: "-" if g is None else f"{g['report_end']['captures']} / {g['report_end']['replays']} / {g['report_end']['graphs']} / {g['ms_per_step_after_warmup']:.1f}"
    cmp_ = os.path.join(R, f"seam_cmp_{arm}_head_main.txt")
    c = open(cmp_).read().strip().split(":",1)[1].split("panel0")[0].strip() if os.path.exists(cmp_) else "-"
    P(f"| {arm} | {f(h)} | {f(m)} | {c} |")
P("")
open(os.path.join(Q, "summary.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
