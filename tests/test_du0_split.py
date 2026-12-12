#!/usr/bin/env python3
"""The du0 split behind gate.py --du0-split (ADI speed item 3, the D1b clamp round, Xi
1797047579): the explicit stage tendency du0 that enters the vertical implicit solve is
-dt x the flux divergence D of the hydro forward plus the forcings. The coordinate forward,
bound to Python for the flag, is affine in its flux arguments (the x1 face fluxes F1, the
horizontal face fluxes F2 + F3 and the x1 face pressure P1) on top of the metric sources, so
the term of one direction follows from a call with the others zeroed.

The test: the sixpanel deck at nghost 4 (the noisy isothermal state), one control step and one
fb rho 3 n 6 multirate step; after every stage, on every panel, (1) the coordinate forward on
the stage's own buffers (F1 minus the implicit solve's posted parts) reproduces the hydro's D in the rho, m1 and E rows to round-off, (2)
the four partial calls (no flux, F1, F2 + F3, P1) sum to the full call in every row to round-off
(affinity; the m2/m3 rows of D carry the hydro's axial-momentum flux form on top), and (3)
the flag's printer runs on every interior cell of the stage. (1) and (2) must hold within TOL
of max |D| of the row; the multirate arm must also report its fast part from stage 1 on.

  python test_du0_split.py [cpu|cuda]
"""
import io
import contextlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "multirate"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WATCHDOG_S = 900
TOL = 1e-11


def interior(blk, t):
    c = blk.module("coord")
    return t[..., c.kl():c.ku() + 1, c.jl():c.ju() + 1, c.il():c.iu() + 1]


def has(t):
    return t is not None and t.numel() > 0


def stage_checks(blocks, mv, w_ins, rows, label, stage):
    """(1) and (2) per block; returns (ok, worst1, worst2)"""
    ok, w1, w2 = True, 0., 0.
    for i, (blk, v) in enumerate(zip(blocks, mv)):
        bufs = dict(blk.named_buffers())
        coord = blk.module("coord")
        F1, F2, F3, P1, D = (bufs.get(k) for k in ("hydro.F1", "hydro.F2", "hydro.F3", "hydro.P1", "hydro.D"))
        w = w_ins[i]
        # the register total F1 carries the implicit solve's posted x1 fluxes; D was
        # taken before that solve (gate.py du0_split removes the same parts)
        F1 = F1.clone()
        for key in ("hydro.K_vic_mass_total_1", "hydro.K_vic_momentum_t_1"):
            t = bufs.get(key)
            if has(t) and tuple(t.shape) == tuple(F1.shape):
                F1 = F1 - t
        f2 = F2 if has(F2) else None
        f3 = F3 if has(F3) else None
        p1 = P1 if has(P1) else None
        full = coord.forward(w, F1, f2, f3, p1).double()
        zero1 = torch.zeros_like(F1)
        p1z = torch.zeros_like(P1) if has(P1) else None
        D0 = coord.forward(w, zero1, None, None, p1z).double()
        Dv = coord.forward(w, F1, None, None, p1z).double() - D0
        Dh = coord.forward(w, zero1, f2, f3, p1z).double() - D0
        Dp = (coord.forward(w, zero1, None, None, P1).double() - D0) if has(P1) else torch.zeros_like(D0)
        Di = interior(blk, D.double())
        scale = Di.abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
        r1 = (interior(blk, full) - Di).abs().flatten(1).max(dim=1).values / scale
        # the m2/m3 rows are left out of the D comparison: the hydro adds its axial-momentum
        # flux form to those rows after the divergence; the split reports rho, m1 and E
        r2 = (interior(blk, D0 + Dv + Dh + Dp) - interior(blk, full)).abs().flatten(1).max(dim=1).values / scale
        a = max(float(r1[r]) for r in rows.values())
        b = float(r2.max())
        this = a <= TOL and b <= TOL
        ok = ok and this
        w1, w2 = max(w1, a), max(w2, b)
        print(f"du0 split: {label} block {i} stage {stage}: coordinate forward vs hydro D (rho/m1/E) {a:.1e}, "
              f"partial calls vs the full call (all rows) {b:.1e}: {'ok' if this else 'FAIL'}", flush=True)
    return ok, w1, w2


def run_arm(nghost, multirate, device, rho, states, label, rows):
    from test_multirate_fb_corners import build
    from gate import du0_split
    mesh, blocks, mv = build(nghost, multirate, device, states)
    dt = rho * float(mesh.max_time_step(mv))
    ok = True
    ybar_prev = None
    fast_lines = 0
    for s in range(4):
        w_ins = [v["hydro_w"].clone() for v in mv]
        starts = [v["hydro_u"].clone() for v in mv]
        mesh.forward(mv, dt, s)
        this, _, _ = stage_checks(blocks, mv, w_ins, rows, label, s)
        ok = ok and this
        masks = {i: {s: torch.ones(interior(blk, v["hydro_u"]).shape[1:], dtype=torch.bool)}
                 for i, (blk, v) in enumerate(zip(blocks, mv))}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            du0_split(blocks, mv, starts, w_ins, ybar_prev, s, masks, dt, 0, label)
        lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("du0-split")]
        if len(lines) != len(blocks):
            print(f"du0 split: {label} stage {s}: printer gave {len(lines)} lines for {len(blocks)} blocks: FAIL")
            ok = False
        fast_lines += sum("; fast:" in ln for ln in lines)
        if lines:
            print(lines[0][:400], flush=True)
        if multirate:
            ybar_prev = [blk.state_storage("multirate.ybar").clone() for blk in blocks]
    if multirate and fast_lines != 3 * len(blocks):
        print(f"du0 split: {label}: fast part on {fast_lines} lines, expected {3 * len(blocks)} (stages 1-3): FAIL")
        ok = False
    return ok


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    from snapy import kIDN, kIV1, kIPR
    from test_multirate_fb_corners import start_states
    rows = {"rho": kIDN, "m1": kIV1, "E": kIPR}
    states = start_states(dev)
    ok = run_arm(4, None, dev, 1.0, states, "control", rows)
    ok = run_arm(4, {"substeps": 6, "fast-operator": "fb"}, dev, 3.0, states, "fb", rows) and ok
    print("du0 split: " + ("PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
