#!/usr/bin/env python3
"""Regression checks of the multirate step's forcing and coefficient sourcing
(the step-2 review of 1a7c8913, Jiachen; Xi's ruling 1796710998 item 3).
Both fail at 1a7c8913 and pass at the head that carries the fixes.

  forcing     rev 7 section 1: the stage forcing is F_i = sum_j w_ij R(Y_j),
              kept as c_i dt F_i = w1 c_{i-1} dt F_{i-1} + w2 du_i with
              c_0 dt F_0 = 0 (the Butcher form of rk3s4). The stage tendency
              du_i = dt R(Y_{i-1}) is obtained independently from a control
              mesh (no multirate) whose state is overwritten with the
              multirate arm's Y_{i-1} before each stage: its combine gives
              Y_i^c = w0 u0 + w1 Y_{i-1} + w2 du_i. The identity is checked on
              the stored c_i dt F_i (multirate.cf) to TOL relative per stage.
              The old forcing, w1 (Y_{i-1} - u0) + w2 du_i, carries the
              previous stage's fast increment; its distance from the Butcher
              value is printed (nonzero from stage 2 on when the fast part is
              nonzero), and at 1a7c8913 the storage multirate.cf does not
              exist, so the check fails there.
  freeze      the coefficients of a step are frozen from the step's conserved
              state: a corrupted hydro_w before stage 0 (the primitives are
              refreshed by the next advance, so the hydro path does not read
              it) must leave the step bitwise unchanged. At 1a7c8913 the
              freeze read vars["hydro_w"], so the corrupted run differs.

Deck: the periodic Cartesian slab of test_multirate_zero (one block), with
a vertical velocity; substeps 4 so the fast part is nonzero.

  python test_multirate_forcing.py [cpu|cuda]
"""
import math
import os
import sys
import tempfile

import torch
import yaml

import test_multirate_zero as tz

NSUB = 4
TOL = 1.0e-12
WATCHDOG_S = 600


def build(substeps, device):
    from snapy import Mesh, MeshOptions
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(tz.deck(1, 1, substeps), f)
    f.close()
    mesh = Mesh(MeshOptions.from_yaml(f.name))
    os.unlink(f.name)
    blocks = list(mesh.blocks)
    dev = torch.device(device)
    mv = []
    for b in blocks:
        b.to(dev, torch.float64)
        buf = dict(b.named_buffers())
        x1, x2, x3 = buf["coord.x1v"].cpu(), buf["coord.x2v"].cpu(), buf["coord.x3v"].cpu()
        X3, X2, X1 = torch.meshgrid(x3, x2, x1, indexing="ij")
        w = buf["hydro.D"].detach().clone().zero_().cpu()
        w[0] = 1.2 * (1. + tz.field(X1, X2, X3))
        w[4] = 1.e5 * (1. + 0.5 * tz.field(X1, X3, X2))
        w[1] = 2. * tz.field(X1, X2, X3) * torch.sin(math.pi * X1 / 1.e3)
        w[2] = 20. + 30. * tz.field(X1, X2, X3)
        w[3] = -10. + 30. * tz.field(X1, X3, X2)
        mv.append({"hydro_w": w.to(dev)})
    mv, _ = mesh.initialize(mv)
    mesh.set_cycle(1)
    return mesh, blocks, mv


def eos_of(blk):
    for _, m in blk.named_modules():
        if type(m).__name__ in ("IdealMoist", "IdealGas", "MoistMixture"):
            return m
    raise RuntimeError("no EOS module on the block")


def interior(t):
    ng = tz.NG
    return t[..., ng:-ng, ng:-ng, ng:-ng]


def check_forcing(dev):
    mesh, blocks, mv = build(NSUB, dev)
    ctrl, cblocks, cv = build(None, dev)
    blk, cblk = blocks[0], cblocks[0]
    weights = [(s.wght0(), s.wght1(), s.wght2()) for s in blk.module("intg").stages]
    dt = 0.5 * float(mesh.max_time_step(mv))
    cv[0]["hydro_u"].copy_(mv[0]["hydro_u"])
    cv[0]["hydro_w"].copy_(mv[0]["hydro_w"])
    u0 = interior(mv[0]["hydro_u"]).clone()
    cf_prev = torch.zeros_like(u0)
    fails = 0
    for i, (w0, w1, w2) in enumerate(weights):
        y_prev = mv[0]["hydro_u"].clone()
        # the control's stage i on the multirate arm's Y_{i-1}: its combine
        # gives Y_i^c = w0 u0 + w1 Y_{i-1} + w2 du_i with the same u0 (both
        # started this step from the same state)
        if i > 0:
            cv[0]["hydro_u"].copy_(y_prev)
            eos_of(cblk).compute("U->W", [cv[0]["hydro_u"], cv[0]["hydro_w"]])
        ctrl.forward(cv, dt, i)
        yc = interior(cv[0]["hydro_u"])
        du = (yc - w0 * u0 - w1 * interior(y_prev)) / w2
        mesh.forward(mv, dt, i)
        try:
            cf = interior(blk.state_storage("multirate.cf")).clone()
        except RuntimeError as err:
            print(f"forcing: stage {i}: no multirate.cf storage ({str(err)[:80]}): FAIL", flush=True)
            return 1
        butcher = w1 * cf_prev + w2 * du
        old = w1 * (interior(y_prev) - u0) + w2 * du
        scale = float(butcher.abs().max())
        err = float((cf - butcher).abs().max()) / scale
        dist = float((old - butcher).abs().max()) / scale
        ok = err <= TOL
        fails += int(not ok)
        print(f"forcing: stage {i}: |cf - (w1 cf_prev + w2 du)| / scale {err:.3e} {'ok' if ok else 'FAIL'}; "
              f"the old forcing w1 (Y_prev - u0) + w2 du is {dist:.3e} away", flush=True)
        cf_prev = cf
    return fails


def check_freeze(dev):
    from snapy import kIPR
    out = []
    for corrupt in (False, True):
        mesh, blocks, mv = build(NSUB, dev)
        dt = 0.5 * float(mesh.max_time_step(mv))
        for s in range(4):
            mesh.forward(mv, dt, s)
        if corrupt:  # stale primitives at the next stage 0: the step must not read them
            mv[0]["hydro_w"][kIPR] *= 1.5
        for s in range(4):
            mesh.forward(mv, dt, s)
        out.append(mv[0]["hydro_u"].clone())
    diff = float((out[0] - out[1]).abs().max())
    ok = diff == 0.
    print(f"freeze: step with a corrupted hydro_w before stage 0 vs the clean step: max |diff| {diff:.3e} "
          f"{'bitwise ok' if ok else 'FAIL (the coefficients read the stale primitives)'}", flush=True)
    return int(not ok)


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    fails = check_forcing(dev) + check_freeze(dev)
    faulthandler.cancel_dump_traceback_later()
    print("PASSED" if fails == 0 else f"FAILED ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
