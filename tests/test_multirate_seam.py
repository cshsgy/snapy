#!/usr/bin/env python3
"""The multirate step's panel seams on the six-panel cubed sphere (CUDA).

  conservation  (design delta r3, section 7, test 3) one stage from the same
                state with substeps 4 against the explicit stage (substeps 0):
                the fast part changes total mass and total energy by at most
                TOL relative with the per-stage seam-cell correction, and by
                more than FLOOR without it (integration.multirate.seam-
                correction: false), so the test fails without the correction
  tracer        (test 7) a constant vapor mixing ratio (a species row with no
                reactions) stays constant to TOL_TRACER through a stage with
                substeps 4, seam cells included (the reconciled mass flux)

  python test_multirate_seam.py [conservation|tracer ...]
"""
import faulthandler
import sys

import torch

from cuda_build import build_has_cuda, skip
import test_cubed_sphere_capture as tcs

NSUB = 4
TOL = 1.0e-13
# the seam defect of one stage on this deck is ~1e-10 relative (measured 8e-11
# mass, 1e-10 energy); FLOOR sits two decades above round-off and two below it
FLOOR = 1.0e-12
TOL_TRACER = 1.0e-14
WATCHDOG_S = 600
Y_VAPOR = 0.005


def make(substeps, seam=True, species=False):
    base_deck, base_make = tcs.deck, tcs.make

    def patched(*args):
        d = base_deck(*args)
        d["integration"]["type"] = "rk3s4"
        d["integration"]["implicit-scheme"] = 1
        if substeps is not None:
            d["integration"]["multirate"] = {"substeps": substeps, "seam-correction": seam}
        if species:  # a transported species row, no reactions: kintera
            # registers a vapor without a reaction only with phase gas
            d["species"] = d["species"] + [
                {"name": "H2O", "composition": {"H": 2, "O": 1}, "cv_R": 1.534301,
                 "u0_R": 0., "phase": "gas"}]
        return d

    tcs.deck = patched
    try:
        return base_make("eager", False, False, False)
    finally:
        tcs.deck = base_deck


def interior(blk, t):
    c = blk.module("coord")
    return t[..., c.kl():c.ku() + 1, c.jl():c.ju() + 1, c.il():c.iu() + 1]


def totals(blocks, mv):
    from snapy import kIDN, kIPR
    mass = energy = 0.
    for blk, v in zip(blocks, mv):
        vol = interior(blk, blk.module("coord").cell_volume().double())
        u = interior(blk, v["hydro_u"])
        mass += float((u[kIDN] * vol).sum())
        energy += float((u[kIPR] * vol).sum())
    return mass, energy


def stage_change(substeps, seam):
    """mass and energy of the state after one stage (stage 0) against the
    explicit stage from the same initial state"""
    ref, rb, rv = make(0)
    arm, ab, av = make(substeps, seam)
    dt = 0.5 * float(ref.max_time_step(rv))
    ref.forward(rv, dt, 0)
    arm.forward(av, dt, 0)
    m0, e0 = totals(rb, rv)
    m1, e1 = totals(ab, av)
    return abs(m1 - m0) / abs(m0), abs(e1 - e0) / abs(e0)


def check_conservation():
    dm, de = stage_change(NSUB, True)
    print(f"conservation: with the seam correction, fast part's mass change {dm:.3e}, "
          f"energy change {de:.3e} (tol {TOL})", flush=True)
    dm0, de0 = stage_change(NSUB, False)
    print(f"conservation: without it, mass change {dm0:.3e}, energy change {de0:.3e} "
          f"(must exceed {FLOOR})", flush=True)
    assert dm <= TOL and de <= TOL, (dm, de)
    assert max(dm0, de0) > FLOOR, (dm0, de0)


def check_tracer():
    from snapy import kIDN, kICY
    mesh, blocks, mv = make(NSUB, True, species=True)
    # the vapor row over every cell, ghosts included, converted in place
    # with the block's EOS (a second mesh.initialize does not return)
    for blk, v in zip(blocks, mv):
        eos = next(m for _, m in blk.named_modules() if type(m).__name__ == "IdealMoist")
        w = v["hydro_w"]
        w[kICY] = Y_VAPOR
        eos.compute("W->U", [w, v["hydro_u"]])
    dt = 0.5 * float(mesh.max_time_step(mv))
    worst = 0.
    for s in range(4):
        mesh.forward(mv, dt, s)
        for blk, v in zip(blocks, mv):
            u = interior(blk, v["hydro_u"])
            y = u[kICY] / (u[kIDN] + u[kICY])
            worst = max(worst, float((y - Y_VAPOR).abs().max()) / Y_VAPOR)
        print(f"tracer: stage {s}, max relative deviation of the mixing ratio {worst:.3e}",
              flush=True)
    assert worst <= TOL_TRACER, worst


def main():
    if not build_has_cuda():
        skip("CUDA unavailable")
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    only = set(sys.argv[1:])
    if not only or "conservation" in only:
        check_conservation()
    if not only or "tracer" in only:
        check_tracer()
    faulthandler.cancel_dump_traceback_later()
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
