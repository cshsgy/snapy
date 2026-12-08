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


def dt_drift(records, lo, hi):
    """(max dt - min dt) / dt at the window's first step, over records[lo..hi]"""
    dts = [rec["dt"] for rec in records[lo:hi + 1]]
    return (max(dts) - min(dts)) / dts[0] if dts and dts[0] > 0 else None


def arm_rule(ranks, control, baseline=10, factor=2.0, band=(0.5, 2.0), readable=0.1, max_drift=0.01):
    """the (iv-b) growth rule as the arm comparison, relative to the control
    (Xi 1796751138): per row, over the same simulated time,
      own       the multirate arm's stage-increment ratio, last step over the
                baseline step; the absolute condition: own <= factor
      control   the control's stage-increment ratio read at its steps nearest
                the multirate arm's baseline and end times
      ruled     own / control; the relative condition: band[0] <= ruled <= band[1]
      literal   the multirate growth_norm ratio over the control's
                stage-increment ratio over the same step indices (Xi
                1796710166), printed only
    A row is GROWING when own exceeds the factor or ruled exceeds the band, and
    OVER-DAMPED when ruled falls below it. The increments are per step, so each
    arm's dt may drift by at most max_drift over its window, (max dt - min dt)
    / dt at the window's first step; more fails the run. The control is not required to be
    flat: the common spin-down of both arms cancels in the ratio. A control row
    whose ratio is below `readable` (or whose endpoint is zero with a nonzero
    baseline) cannot be read and fails the summary instead of being skipped."""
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
    drifted = False
    for arm, recs, lo, hi in (("multirate", mr, baseline - 1, n - 1), ("control", cr, cb_i, ce_i)):
        d = dt_drift(recs, lo, hi)
        dts = [rec["dt"] for rec in recs[lo:hi + 1]]
        over = d is not None and d > max_drift
        drifted |= over
        print(f"  dt drift, {arm} arm over its window: {100 * d:.3g}% (dt {min(dts):.6g} .. {max(dts):.6g} s)"
              f"{'  REPORTED: above ' + f'{100 * max_drift:g}%' + ', the per-step increments are not comparable' if over else ''}")
    print(f"  {'row':>6s} {'literal':>9s} {'own':>9s} {'ruled':>9s} {'control':>9s}  note")
    growing, damped, unreadable = [], [], []
    for r, name in enumerate(rows):
        mg_b, mg_e = mr[baseline - 1]["growth_norm"][r], mr[n - 1]["growth_norm"][r]
        mi_b, mi_e = mr[baseline - 1]["stage_increment_norm"][r], mr[n - 1]["stage_increment_norm"][r]
        cs_b, cs_e = cr[baseline - 1]["stage_increment_norm"][r], cr[nc - 1]["stage_increment_norm"][r]
        ct_b, ct_e = cr[cb_i]["stage_increment_norm"][r], cr[ce_i]["stage_increment_norm"][r]
        literal = (mg_e / mg_b) / (cs_e / cs_b) if mg_b > 0 and cs_b > 0 and cs_e > 0 else None
        own = mi_e / mi_b if mi_b > 0 else None
        control_ratio = ct_e / ct_b if ct_b > 0 else None
        ruled = own / control_ratio if own is not None and control_ratio else None
        notes = []
        if (mi_b > 0 or ct_b > 0) and (ct_b == 0 or ct_e == 0):
            # a baseline without an endpoint on the control (or the reverse):
            # the row cannot be read and the run is not clean
            unreadable.append(name)
            notes.append("control endpoint zero with a nonzero baseline: not readable")
        elif control_ratio is not None and control_ratio < readable:
            unreadable.append(name)
            notes.append(f"control ratio below {readable}: not readable")
        elif ruled is None:
            notes.append("skipped (zero reference)")
        else:
            if own > factor:
                growing.append(name)
                notes.append(f"GROWING (own ratio above {factor})")
            if ruled > band[1]:
                if name not in growing:
                    growing.append(name)
                notes.append(f"GROWING (above {band[1]} x the control)")
            elif ruled < band[0]:
                damped.append(name)
                notes.append(f"OVER-DAMPED (below {band[0]} x the control)")
            if not (1. / factor <= control_ratio <= factor):
                notes.append("control not flat (common-mode, cancels in ruled)")
        fmt = lambda x: f"{x:9.3g}" if x is not None else f"{'-':>9s}"
        print(f"  {name:>6s} {fmt(literal)} {fmt(own)} {fmt(ruled)} {fmt(control_ratio)}  {', '.join(notes)}")
    per_step = band[1] ** (1.0 / max(1, n - baseline))
    verdict = "STABLE" if not growing and not damped else \
        " ".join(x for x in [("GROWING " + str(growing)) if growing else "", ("OVER-DAMPED " + str(damped)) if damped else ""] if x)
    print(f"  arm rule verdict (relative to the control, band {band}, own <= {factor}): {verdict} "
          f"(band top {band[1]} over {n - baseline} steps = {per_step:.6f} per step)")
    if unreadable:
        print(f"  arm rule caution: the control's own stage-increment ratio over the window is not readable for "
              f"{unreadable}; those rows cannot be judged and the pair is not clean")
    return not growing and not damped and not truncated and not unreadable and not drifted


if __name__ == "__main__":
    main()
