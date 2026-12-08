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
    lines = [f"{run}: {r0['arm']}, {r0['execution']}{' strict' if r0['strict'] else ''}, "
             f"world {r0['world']}, big step {r0['dt_big']:.6g} s (acoustic {r0['dt_acoustic']:.6g} s), "
             f"{s['accepted_steps']} steps, {'STABLE' if s['stable'] else 'GROWING'}"
             f"{' (' + s['reason'] + ')' if s['reason'] else ''}"]
    for r in ranks:
        ss = r["summary"]
        lines.append(f"  rank {r['rank']}: identity violations {len(ss['identity_violations'])}, "
                     f"re-captures {ss['recaptures_total']}, final report {ss['final_report']}, "
                     f"wall/sim {ss['wall_per_simulated_second']}")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--control")
    args = ap.parse_args()
    control = load(args.control) if args.control else None
    if control:
        for line in describe(args.control, control):
            print(line)
        c = control[0]["summary"]["wall_per_simulated_second"]
    for run in args.runs:
        ranks = load(run)
        for line in describe(run, ranks):
            print(line)
        if control:
            m = max(r["summary"]["wall_per_simulated_second"] or float("inf") for r in ranks)
            cm = max(r["summary"]["wall_per_simulated_second"] or float("inf") for r in control)
            print(f"  S = control / multirate (slowest rank each) = {cm / m:.4g}" if m and cm else "  S: no timed steps")


if __name__ == "__main__":
    main()
