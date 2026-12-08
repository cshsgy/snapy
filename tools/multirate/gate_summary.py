#!/usr/bin/env python3
"""Summarise gate.py runs: per run the per-rank verdicts (stable, identity
violations, re-captures, floor/redo marks), the reduced growth factors, the
wall time per simulated second, and with --control the speed-up
S = (control wall per simulated second) / (multirate wall per simulated second)
from the timed steps of each run (design delta r3, section 7 (ii), (iv)).

  python gate_summary.py RUN_DIR [RUN_DIR ...] [--control CONTROL_DIR]
"""
import argparse
import glob
import json
import os
import sys


def load(run):
    ranks = []
    for f in sorted(glob.glob(os.path.join(run, "rank-*.json"))):
        with open(f) as fh:
            ranks.append(json.load(fh))
    if not ranks:
        raise SystemExit(f"{run}: no rank-*.json")
    return ranks


def describe(run, ranks):
    r0 = ranks[0]
    s = r0["summary"]
    step = (f"its own step, {r0['dt_acoustic']:.6g} s at cfl {r0.get('cfl', 1.0)}" if r0["control"]
            else f"big step {r0['dt_big']:.6g} s (acoustic {r0['dt_acoustic']:.6g} s)")
    lines = [f"{run}: {r0['arm']}, {r0['execution']}{' strict' if r0['strict'] else ''}, "
             f"world {r0['world']}, {step}, "
             f"{s['accepted_steps']} steps, {'STABLE' if s['stable'] else 'GROWING'}"
             f"{' (' + s['reason'] + ')' if s['reason'] else ''}"]
    for r in ranks:
        ss = r["summary"]
        lines.append(f"  rank {r['rank']}: identity violations {len(ss['identity_violations'])}, "
                     f"re-captures {ss['recaptures_total']}, final report {ss['final_report']}, "
                     f"forward-only wall/sim {ss.get('forward_per_simulated_second')}, "
                     f"whole-step wall/sim {ss['wall_per_simulated_second']}")
        fw = ss.get("timed_forward") or 0.
        rw = ss.get("redone_wall_total") or 0.
        lines.append(f"  rank {r['rank']}: steps {ss['accepted_steps']}, attempts {ss.get('attempts_total', '-')}, "
                     f"retries {ss.get('retries_total', '-')}, time in redone attempts {rw:.3f} s"
                     f"{f' ({100 * rw / fw:.1f}% of the timed forward wall)' if fw > 0 else ''}")
        for v in ss["identity_violations"][:5]:
            lines.append(f"    violation: {v}")
        for rec in r["records"]:
            for line in rec["recaptures"]:
                lines.append(f"    re-capture at step {rec['step']}: {line}")
    g = s.get("growth_factor_end_over_baseline")
    if g:
        lines.append("  growth factor end/baseline per row: " +
                     ", ".join(f"{k} {v:.4g}" if v is not None else f"{k} skipped" for k, v in g.items()))
    marks = [(rec["step"], rec["redo_flag"], rec["floor_mark"], rec["nan_mark"]) for rec in r0["records"]
             if rec["redo_flag"] or rec["floor_mark"] or rec["nan_mark"]]
    if marks:
        lines.append(f"  marks (step, redo, floor, nan): {marks[:10]}")
    return lines


def speedup(ranks, control, key):
    """S = control over multirate, each the slowest rank's wall per simulated
    second under the given timing key; None when a run has no timed steps"""
    m = [r["summary"].get(key) for r in ranks]
    c = [r["summary"].get(key) for r in control]
    if any(x is None for x in m + c):
        return None
    return max(c) / max(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--control")
    args = ap.parse_args()
    control = load(args.control) if args.control else None
    failed = False
    if control:
        for line in describe(args.control, control):
            print(line)
        failed |= any(r["summary"]["identity_violations"] for r in control)
    for run in args.runs:
        ranks = load(run)
        for line in describe(run, ranks):
            print(line)
        failed |= any(r["summary"]["identity_violations"] for r in ranks)
        # a run that read growing on its own (a retry on the multirate arm,
        # a redo flag after the attempts, a floor or NaN mark, a non-finite
        # state) fails the summary whatever the arm comparison says
        failed |= not all(r["summary"]["stable"] for r in ranks)
        if control:
            s_fwd = speedup(ranks, control, "forward_per_simulated_second")
            s_wall = speedup(ranks, control, "wall_per_simulated_second")
            print(f"  S (forward-only timing, the gate's reading) = {s_fwd:.4g}" if s_fwd else
                  "  S (forward-only timing): not recorded on one of the runs")
            print(f"  S (whole-step wall incl. diagnostics, the old reading) = {s_wall:.4g}" if s_wall else
                  "  S (whole-step wall): no timed steps")
            mr = sum(r["summary"].get("retries_total", 0) for r in ranks)
            cr = sum(r["summary"].get("retries_total", 0) for r in control)
            print(f"  retries: multirate arm {mr}, control {cr}" +
                  ("  REPORTED: the multirate arm retries where the control does not" if mr > cr else ""))
            failed |= mr > cr
            failed |= not arm_rule(ranks, control)
        elif not ranks[0]["control"]:
            print("  arm rule: no --control run given, not applied")
            failed = True
    # exit status: non-zero on any gate failure (a growing row under the ruled
    # reading, a control that does not reach the window, an identity
    # violation, a multirate run without its control)
    sys.exit(1 if failed else 0)


def arm_rule(ranks, control, baseline=10, factor=2.0, flat_tolerance=2.0):
    """the (iv-b) growth rule as the arm comparison (Xi 1796710427): per row,
    both readings are printed and the verdict uses the second:
      literal   the multirate arm's growth_norm ratio (last step over the
                baseline step) over the control's stage-increment ratio over
                the same step indices (Xi 1796710166)
      ruled     the stage-increment norm on both arms over the same simulated
                time: the multirate ratio (last step over the baseline step)
                over the control's ratio read at its step nearest the
                multirate arm's end time (and nearest its baseline time)
    A row is growing when the ruled ratio exceeds the factor. The control's
    own ratio over the window is printed next to each row; when it is far
    from flat (outside 1/flat_tolerance .. flat_tolerance) the summary says
    so instead of reading the row as clean."""
    mr = ranks[0]["records"]
    cr = control[0]["records"]
    if len(mr) <= baseline or len(cr) <= baseline:
        print(f"  arm rule: fewer than {baseline + 1} steps on an arm, not applied")
        return False
    rows = ranks[0]["rows"]
    n = len(mr)
    t0, t_end = mr[baseline - 1]["t"], mr[n - 1]["t"]
    # the control's steps nearest the multirate arm's baseline and end times
    cb_i = min(range(len(cr)), key=lambda i: abs(cr[i]["t"] - t0))
    ce_i = min(range(len(cr)), key=lambda i: abs(cr[i]["t"] - t_end))
    nc = min(len(mr), len(cr))
    print(f"  arm rule: multirate steps {baseline}..{n} (t {t0:.6g} .. {t_end:.6g} s); control steps nearest in time "
          f"{cb_i + 1}..{ce_i + 1} (t {cr[cb_i]['t']:.6g} .. {cr[ce_i]['t']:.6g} s); literal reading over steps {baseline}..{nc}")
    short = (t_end - cr[ce_i]["t"]) / max(t_end - t0, 1e-300)
    truncated = short > 0.02
    if truncated:
        print(f"  arm rule caution: the control run ends at t {cr[ce_i]['t']:.6g} s, {100 * short:.0f}% of the window before "
              f"the multirate arm's end; the ruled reading is over a shorter simulated time than the rule asks for, "
              f"a control run reaching t {t_end:.6g} s is needed for the verdict")
    print(f"  {'row':>6s} {'literal':>9s} {'ruled':>9s} {'control':>9s}  note")
    growing, not_flat = [], []
    for r, name in enumerate(rows):
        mg_b, mg_e = mr[baseline - 1]["growth_norm"][r], mr[n - 1]["growth_norm"][r]
        mi_b, mi_e = mr[baseline - 1]["stage_increment_norm"][r], mr[n - 1]["stage_increment_norm"][r]
        cs_b, cs_e = cr[baseline - 1]["stage_increment_norm"][r], cr[nc - 1]["stage_increment_norm"][r]
        ct_b, ct_e = cr[cb_i]["stage_increment_norm"][r], cr[ce_i]["stage_increment_norm"][r]
        literal = (mg_e / mg_b) / (cs_e / cs_b) if mg_b > 0 and cs_b > 0 and cs_e > 0 else None
        control_ratio = ct_e / ct_b if ct_b > 0 else None
        ruled = (mi_e / mi_b) / control_ratio if mi_b > 0 and control_ratio else None
        note = ""
        if ruled is None and (mi_b > 0 or ct_b > 0) and (ct_b == 0 or ct_e == 0):
            # a baseline without an endpoint on the control (or the reverse):
            # the row cannot be read and the run is not clean
            not_flat.append(name)
            note = "control endpoint zero with a nonzero baseline: not readable"
        elif ruled is None:
            note = "skipped (zero reference)"
        else:
            if ruled > factor:
                growing.append(name)
                note = "GROWING"
            if control_ratio is not None and not (1. / flat_tolerance <= control_ratio <= flat_tolerance):
                not_flat.append(name)
                note += (", " if note else "") + "control not flat"
        fmt = lambda x: f"{x:9.3g}" if x is not None else f"{'-':>9s}"
        print(f"  {name:>6s} {fmt(literal)} {fmt(ruled)} {fmt(control_ratio)}  {note}")
    per_step = factor ** (1.0 / max(1, n - baseline))
    print(f"  arm rule verdict (ruled reading): {'GROWING ' + str(growing) if growing else 'STABLE'} "
          f"(factor {factor} over {n - baseline} steps = {per_step:.6f} per step)")
    if not_flat:
        print(f"  arm rule caution: the control's own stage-increment ratio over the window is not flat for "
              f"{not_flat}; those rows are not read as clean, the state is still adjusting under the control")
    return not growing and not truncated and not not_flat


if __name__ == "__main__":
    main()
