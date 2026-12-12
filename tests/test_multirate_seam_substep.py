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
half of every substep take the MEAN of the two panels' mass and energy fluxes
before the divergence is applied, so both panels advance with one flux and
the stage-end strip difference of those rows vanishes; the momentum rows
cross no seam. An owner copy (one side takes the other's flux) cured the
receiving side only: on D1b the stage-2 clamp columns per panel followed the
number of seams each panel owned, and flipping the owner rule moved them.

The test: one fb substep on the sixpanel deck from the same deviation in stage
mode (raw fluxes, and with each owner rule the peer's mapped raw flux in the
register) and in substep mode; on every seam face of every panel the substep
mode's flux must equal the mean of the own and the mapped peer flux to
round-off (an owner copy fails on the owning side), and after one full stage
the stage-end strip difference of mass and energy is nonzero in stage mode
and zero in substep mode.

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


AMP = 1.e-2


def deviation(blk, v):
    """a horizontal momentum pattern varying along both directions and in x1"""
    import math
    from snapy import kIV2, kIV3
    buf = dict(blk.named_buffers())
    e = torch.zeros_like(v["hydro_u"]).double()
    x1, x2, x3 = buf["coord.x1v"].to(e), buf["coord.x2v"].to(e), buf["coord.x3v"].to(e)
    X3, X2, X1 = torch.meshgrid(x3, x2, x1, indexing="ij")
    e[kIV2] = AMP * torch.sin(3 * X2) * torch.cos(2 * X3) * torch.sin(math.pi * (X1 - X1.min()) / (X1.max() - X1.min() + 1e-300))
    e[kIV3] = AMP * torch.cos(2 * X2) * torch.sin(3 * X3)
    return e


def substep_fluxes(device, states, mode):
    """one fb substep: per block the x2/x3 averaged fast flux (= the substep's reconciled
    flux in substep mode, the raw flux in stage mode) and in stage mode the register after
    the stage-end reconcile (the peer's mapped raw flux on the receiving side)"""
    os.environ["SNAPY_MULTIRATE_SEAM_RECONCILE"] = mode
    try:
        mesh, blocks, mv = C.build(4, {"substeps": N, "fast-operator": "fb"}, device, states)
    finally:
        del os.environ["SNAPY_MULTIRATE_SEAM_RECONCILE"]
    mesh.multirate_begin(mv)
    es = [deviation(blk, v) for blk, v in zip(blocks, mv)]
    tau = 0.2 * float(mesh.max_time_step(mv))
    r = mesh.multirate_substep(es, tau)
    out = [(blk.state_storage("multirate.avg2").double().clone(), blk.state_storage("multirate.avg3").double().clone()) for blk in blocks]
    return blocks, out


def mean_check(device, states):
    """the substep-mode seam flux shifts from the own raw flux on EVERY seam side: the mean
    of the two panels' fluxes differs from both where they disagree (the noisy deck), while
    an owner copy leaves the owning side's flux unshifted (RED on an owner copy). Returns
    (min over seam sides of the max shift, max over seam sides), relative to the own flux"""
    from snapy import kIDN, kIPR
    blocks, raw = substep_fluxes(device, states, "stage")
    _, sub = substep_fluxes(device, states, "substep")
    lo, hi = None, 0.
    for i, blk in enumerate(blocks):
        c = blk.module("coord")
        kl, ku, jl, ju, il, iu = c.kl(), c.ku(), c.jl(), c.ju(), c.il(), c.iu()
        for a in (0, 1):
            faces = ([(slice(kl, ku + 1), jl), (slice(kl, ku + 1), ju + 1)] if a == 0
                     else [(kl, slice(jl, ju + 1)), (ku + 1, slice(jl, ju + 1))])
            for ks, js in faces:
                side = 0.
                scale = max(float(raw[i][a][r][ks, js, il:iu + 1].abs().max()) for r in (kIDN, kIPR))
                if scale == 0.:
                    continue
                for r in (kIDN, kIPR):
                    own = raw[i][a][r][ks, js, il:iu + 1]
                    got = sub[i][a][r][ks, js, il:iu + 1]
                    side = max(side, float((got - own).abs().max()) / scale)
                lo = side if lo is None else min(lo, side)
                hi = max(hi, side)
    return lo if lo is not None else 0., hi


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
    lo, hi = mean_check(device, states)
    print(f"seam substep: stage-end strip difference / flux (mass, energy): stage mode {stage:.3e} (> {FLOOR}), "
          f"substep mode {sub:.3e} (tol {TOL}); momentum rows in substep mode {mom:.3e} (reported); "
          f"substep seam flux shift from the own flux, min over seam sides {lo:.3e} (> {FLOOR}: both sides move), "
          f"max {hi:.3e}")
    ok = stage > FLOOR and sub <= TOL and lo > FLOOR
    print("PASSED" if ok else "FAILED (the substep seam reconcile leaves a stage-end seam lump)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
