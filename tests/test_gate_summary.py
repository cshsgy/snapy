#!/usr/bin/env python3
"""gate_summary.py exits non-zero on the two synthetic cases of Jiachen's
recheck of e99ffd6d (Xi 1796714107), and zero on a clean pair:

  redo       a multirate run that retried at a halved dt (or stopped on a
             redo flag) reads "growing" on its own; the summary must fail
             it whatever the arm comparison says
  endpoint   a control row with a nonzero baseline and a zero endpoint has
             a control ratio of 0, outside the [0.5, 2] flatness range; the
             summary must fail it as not readable, not skip it
  clean      a flat control and a multirate arm inside the factor, no
             retries, no violations: exit 0
  relative   the rule of Xi 1796751399: own <= 2, own/control in [0.5, 2],
             an unreadable control fails, dt drift over the window <= 1 %

The runs are synthetic rank-0.json files written to a temporary directory;
no Mesh is built, so this runs on any machine.

  python test_gate_summary.py
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "..", "tools", "multirate", "gate_summary.py")
ROWS = ["rho", "m1", "m2", "m3", "E"]


def run(out, control, steps, dt, inc, growth=None, stable=True, reason="", retries=0, attempts=None, dt_at=None):
    """a synthetic run: inc[r](k) and growth[r](k) give the norms at step k; dt_at(k)
    the step's dt when given (else dt)"""
    records = []
    t = 0.
    for k in range(1, steps + 1):
        dt_k = dt_at(k) if dt_at else dt
        t += dt_k
        records.append({"step": k, "t": t, "dt": dt_k, "wall": 0.1, "forward_wall": 0.09,
                        "attempts": 1, "redone_wall": 0.,
                        "growth_norm": [growth[r](k) if growth else 0. for r in range(len(ROWS))],
                        "stage_increment_norm": [inc[r](k) for r in range(len(ROWS))],
                        "redo_flag": 0, "floor_mark": 0, "nan_mark": 0, "finite": True,
                        "report": {"captures": 24, "graphs": 24, "replays": 24 * k, "eager": 0, "cuts": 0,
                                   "host": 0, "recaptures": 0},
                        "delta": None, "recaptures": [], "identity_violations": []})
    summary = {"stable": stable, "reason": reason, "accepted_steps": steps, "timed_steps": steps - 2,
               "timed_wall": 0.1 * (steps - 2), "timed_forward": 0.09 * (steps - 2),
               "timed_simulated": dt * (steps - 2),
               "wall_per_simulated_second": 0.1 / dt, "forward_per_simulated_second": 0.09 / dt,
               "attempts_total": attempts if attempts is not None else steps + retries,
               "retries_total": retries, "redone_wall_total": 0.09 * retries,
               "baseline": None, "growth_factor_end_over_baseline": None,
               "stage_increment_growth_end_over_baseline": None, "identity_violations": [],
               "final_report": records[-1]["report"], "recaptures_total": 0}
    d = {"rank": 0, "world": 1, "device": "cpu", "arm": "control (its own step)" if control else "multirate n=13",
         "control": control, "substeps": None if control else 13, "seam_correction": True,
         "rho": 1.0 if control else 3.0, "courant": 0.5, "cfl": 0.5, "dt_acoustic": dt if control else dt / 3,
         "dt_big": dt, "execution": "cuda-graph", "strict": True, "deck": "synthetic", "checkpoint": None,
         "init": "synthetic", "t0": 0., "cycle0": 0, "rows": ROWS, "records": records, "summary": summary}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "rank-0.json"), "w") as f:
        json.dump(d, f)
    return out


def exit_code(run_dir, control_dir):
    p = subprocess.run([sys.executable, "-I", SUMMARY, run_dir, "--control", control_dir],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def main():
    flat = [lambda k: 1.0e-6] * 5
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        # the control: 48 steps of dt 1 (flat); the multirate arm: 16 steps of dt 3
        ctl = run(os.path.join(tmp, "ctl"), True, 48, 1.0, flat)
        clean = run(os.path.join(tmp, "clean"), False, 16, 3.0, flat, growth=flat)
        code, out = exit_code(clean, ctl)
        print(f"gate summary: clean pair exits {code} (expect 0)", flush=True)
        fails += int(code != 0)
        # case 1: an unflagged redo: the run retried at a halved dt (its own verdict is growing)
        redo = run(os.path.join(tmp, "redo"), False, 16, 3.0, flat, growth=flat, stable=False,
                   reason="retry at a halved dt at step 11", retries=1, attempts=17)
        code, out = exit_code(redo, ctl)
        print(f"gate summary: a multirate run that retried exits {code} (expect non-zero)", flush=True)
        fails += int(code == 0)
        # case 2: a control row with a nonzero baseline and a zero endpoint (ratio 0, outside [0.5, 2])
        zero_end = [lambda k: (1.0e-6 if k <= 20 else 0.0)] + [lambda k: 1.0e-6] * 4
        ctl0 = run(os.path.join(tmp, "ctl0"), True, 48, 1.0, zero_end)
        code, out = exit_code(clean, ctl0)
        print(f"gate summary: a control row with a zero endpoint exits {code} (expect non-zero)", flush=True)
        fails += int(code == 0)
        if "not readable" not in out:
            print("gate summary: the zero-endpoint row is not reported as not readable", flush=True)
            fails += 1
        # the relative rule (Xi 1796751138): a decaying control (ratio 0.44 over the
        # window t 30..48 s, as the D1b gate deck without its forcing) with a multirate arm decaying
        # alike (own 0.5, ruled 1.14) is clean; the same arm decaying to 0.1 of its
        # baseline (ruled 0.23) is over-damped; an arm growing 2.5x with a control
        # growing 2.5x (ruled 1.0) still fails the absolute condition; a control ratio
        # of 0.05 is not readable
        decay = lambda f, k0, span: (lambda k: 1.0e-6 * f ** ((k - k0) / span))
        ctl_decay = run(os.path.join(tmp, "ctl_decay"), True, 48, 1.0, [decay(0.44, 30, 18)] * 5)
        for name, f, expect in (("alike", 0.5, 0), ("damped", 0.1, 1), ("growing", 2.5, 1)):
            arm = run(os.path.join(tmp, name), False, 16, 3.0, [decay(f, 10, 6)] * 5, growth=flat)
            ctl = ctl_decay if name != "growing" else run(os.path.join(tmp, "ctl_grow"), True, 48, 1.0,
                                                           [decay(2.5, 30, 18)] * 5)
            code, out = exit_code(arm, ctl)
            print(f"gate summary: relative rule, multirate {name} exits {code} (expect {'0' if expect == 0 else 'non-zero'})",
                  flush=True)
            fails += int((code == 0) != (expect == 0))
        # dt drift over the window, (max - min) / dt at the window's first step: the
        # control's 0.05 % (303.954 .. 304.118 s, Xi 1796751399) passes, a 2 % swing
        # that comes back fails the run
        for name, swing, expect in (("drift_small", 0.00054, 0), ("drift_large", 0.02, 1)):
            ctl_d = run(os.path.join(tmp, name), True, 48, 1.0, [decay(0.44, 30, 18)] * 5,
                        dt_at=lambda k, sw=swing: 1.0 + sw if 36 <= k <= 40 else 1.0)
            arm = run(os.path.join(tmp, name + "_arm"), False, 16, 3.0, [decay(0.5, 10, 6)] * 5, growth=flat)
            code, out = exit_code(arm, ctl_d)
            print(f"gate summary: control dt swing {100 * swing:.3g}% exits {code} (expect {'0' if expect == 0 else 'non-zero'})",
                  flush=True)
            fails += int((code == 0) != (expect == 0))
        ctl_low = run(os.path.join(tmp, "ctl_low"), True, 48, 1.0, [decay(0.05, 30, 18)] * 5)
        code, out = exit_code(clean, ctl_low)
        print(f"gate summary: a control ratio of 0.05 exits {code} (expect non-zero)", flush=True)
        fails += int(code == 0 or "not readable" not in out)
    print("PASSED" if fails == 0 else f"FAILED ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
