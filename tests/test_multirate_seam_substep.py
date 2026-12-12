#!/usr/bin/env python3
"""The fast flux's panel seams reconciled inside every substep (ADI thread
1797067064).

With the per-stage seam correction alone, the non-owner's seam cells get a
lump at the stage end: -c_i dt times the divergence of the difference between
the owner's averaged fast flux and their own. At a panel corner cell, which
sits on two seams, that one-sided lump fed back into the next stage's flux
mismatch at the same faces: on the tall column at 48 cells per edge plain fb
retried at step 2-3 in the four true corner columns, and on D1b at step 1 (the
four true corner columns, the edge pattern after). Skipping the correction on
the strip ends removed the trigger; halving it (both sides to the mean) did
not.

With SNAPY_MULTIRATE_SEAM_RECONCILE=substep the seam faces of the backward
half of every substep take the owner's mass and energy flux before the
divergence is applied, as the hydro does for the slow flux, so both panels
advance with one flux and the stage-end strip difference of those rows
vanishes; the momentum rows cross no seam (the two panels' tangential rows
differ at O(1) of their own scale at a seam face, and an owner copy of them
made the corner clamps worse).

The test: one fb stage on the sixpanel deck in both modes; at every panel seam
face the reconciled register minus the local fast-flux average of the mass and
energy rows, relative to the flux there, is nonzero in stage mode (the lump
the correction applies) and zero to round-off in substep mode.

  python test_multirate_seam_substep.py [cpu|cuda]
"""
import faulthandler
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_multirate_fb_corners as C  # noqa: E402

WATCHDOG_S = 900
RHO = 3.0
N = 6
TOL = 1e-12       # substep mode
FLOOR = 1e-6      # stage mode must exceed this (the lump exists)


def strip_difference(device, states, mode, rows=None):
    from snapy import kIDN, kIV2, kIV3, kIPR
    rows = rows or (kIDN, kIPR)
    os.environ["SNAPY_MULTIRATE_SEAM_RECONCILE"] = mode  # read by the multirate constructor
    try:
        mesh, blocks, mv = C.build(4, {"substeps": N, "fast-operator": "fb"}, device, states)
    finally:
        del os.environ["SNAPY_MULTIRATE_SEAM_RECONCILE"]
    dt = RHO * float(mesh.max_time_step(mv))
    mesh.forward(mv, dt, 0)
    worst = 0.
    for blk in blocks:
        c = blk.module("coord")
        kl, ku, jl, ju, il, iu = c.kl(), c.ku(), c.jl(), c.ju(), c.il(), c.iu()
        for a in (0, 1):
            reg = blk.state_storage(f"multirate.reg{a + 2}").double()
            avg = blk.state_storage(f"multirate.avg{a + 2}").double()
            dA = reg - avg
            faces = ([(slice(kl, ku + 1), jl), (slice(kl, ku + 1), ju + 1)] if a == 0
                     else [(kl, slice(jl, ju + 1)), (ku + 1, slice(jl, ju + 1))])
            for ks, js in faces:
                for r in rows:
                    scale = float(avg[r][ks, js, il:iu + 1].abs().max())
                    if scale == 0.:
                        continue
                    worst = max(worst, float(dA[r][ks, js, il:iu + 1].abs().max()) / scale)
    return worst


def main():
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("cuda not available; skipped")
        return
    torch.manual_seed(0)
    states = C.start_states(device)
    from snapy import kIV2, kIV3
    stage = strip_difference(device, states, "stage")
    sub = strip_difference(device, states, "substep")
    mom = strip_difference(device, states, "substep", rows=(kIV2, kIV3))
    print(f"seam substep: stage-end strip difference / flux (mass, energy): stage mode {stage:.3e} (> {FLOOR}), "
          f"substep mode {sub:.3e} (tol {TOL}); momentum rows in substep mode {mom:.3e} (reported)")
    ok = stage > FLOOR and sub <= TOL
    print("PASSED" if ok else "FAILED (the substep seam reconcile leaves a stage-end seam lump)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
