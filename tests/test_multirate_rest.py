#!/usr/bin/env python3
"""The multirate step's rest state on the six-panel cubed sphere (CUDA).

A horizontally uniform hydrostatic state at rest (design delta r3, section
7, test 10): the perturbation e = u0 - Ybar_i is then uniform along every
face line, the Godunov state is dp* = dp on every face, and the momentum
tendency D_n(R_f^{-1}(dp*, 0)) - dp S_n cancels discretely through the metric
source S_n = D_n(R_f^{-1}(1, 0)), so substeps 4 and the explicit stage
(substeps 0) agree to round-off: every row within TOL of each other over
NSTEPS steps, the momentum rows against the scale rho c of the state.

  python test_multirate_rest.py
"""
import faulthandler
import sys

import torch

from cuda_build import build_has_cuda, skip
import test_cubed_sphere_capture as tcs

NSTEPS = 10
NSUB = 4
TOL = 1.0e-13
WATCHDOG_S = 600


def make(substeps):
    base_deck, base_make = tcs.deck, tcs.make

    def patched(*args):
        d = base_deck(*args)
        d["integration"]["type"] = "rk3s4"
        d["integration"]["implicit-scheme"] = 1
        if substeps is not None:
            d["integration"]["multirate"] = {"substeps": substeps}
        return d

    tcs.deck = patched
    try:
        mesh, blocks, mv = base_make("eager", False, False, False)
    finally:
        tcs.deck = base_deck
    # the state at rest, horizontally uniform: p(z) isothermal, no wind, no
    # bubble (the deck's own make puts a bubble and a zonal wind). Written
    # over every cell, ghosts included, from the ghost-extended x1v, and
    # converted with the block's EOS in place: a second mesh.initialize on
    # the initialized mesh does not return
    from snapy import kIDN, kIPR, kIV1, kIV2, kIV3
    rd, t0 = 287.0, 280.0
    for b, v in zip(blocks, mv):
        eos = next(m for _, m in b.named_modules() if type(m).__name__ == "IdealMoist")
        x1v = dict(b.named_buffers())["coord.x1v"].double()
        z = x1v.view(1, 1, -1) - 6.371e6
        w = v["hydro_w"]
        p = 1.0e5 * torch.exp(-9.8 * z / (rd * t0))
        w[kIPR] = p.expand_as(w[kIPR])
        w[kIDN] = (p / (rd * t0)).expand_as(w[kIDN])
        w[kIV1] = 0.
        w[kIV2] = 0.
        w[kIV3] = 0.
        eos.compute("W->U", [w, v["hydro_u"]])
    return mesh, blocks, mv


def interior(blk, t):
    c = blk.module("coord")
    return t[..., c.kl():c.ku() + 1, c.jl():c.ju() + 1, c.il():c.iu() + 1]


def main():
    if not build_has_cuda():
        skip("CUDA unavailable")
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    from snapy import kIDN, kIPR
    ref, rb, rv = make(0)
    arm, ab, av = make(NSUB)
    dt = 0.5 * float(ref.max_time_step(rv))
    worst = [0.] * 5
    for n in range(NSTEPS):
        for s in range(4):
            ref.forward(rv, dt, s)
            arm.forward(av, dt, s)
        for blk, x, y in zip(ab, av, rv):
            ua, ub = interior(blk, x["hydro_u"]), interior(blk, y["hydro_u"])
            # the momentum scale rho c of the state (ideal gas, gamma 1.4)
            rho, p = ub[kIDN], None
            w = interior(blk, y["hydro_w"])
            c = torch.sqrt(1.4 * w[4] / w[0])
            scale = [float(ub[kIDN].abs().max()), float((rho * c).max()),
                     float((rho * c).max()), float((rho * c).max()), float(ub[kIPR].abs().max())]
            for r in range(5):
                worst[r] = max(worst[r], float((ua[r] - ub[r]).abs().max()) / scale[r])
        print(f"rest: step {n}, substeps {NSUB} vs 0, max rel per row "
              f"{['%.1e' % e for e in worst]}", flush=True)
    ok = max(worst) <= TOL
    print("PASSED" if ok else "FAILED")
    faulthandler.cancel_dump_traceback_later()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
