#!/usr/bin/env python3
"""The horizontal multirate step (round 3 variant B): the operator-zero path.

integration.multirate.substeps = 0 keeps every call of the multirate stage
loop (the restart from u0, the forcing state Ybar_i, the two exchanges per
substep) and zeroes the fast tendency, so each stage is the explicit rk3s4
stage with its sums reordered: every conservative row must agree with
unmodified main to 1e-13 relative per row over the window (design delta r3,
section 7, test 1 and gate (i-a), short form). With substeps = 1 the fast
operator acts and the stage differs from main by its splitting term, which is
how this test fails on main, where the option is not read.

Deck: a periodic Cartesian slab (x1 reflecting), ideal gas, lmars, weno5,
rk3s4, a smooth field with a horizontal wind; one block, and 2 x 2 blocks in
one process (block seams in both horizontal directions).

With substeps = 4 on the periodic slab the fast part is a flux divergence
over faces that two blocks compute identically, so the total mass, energy and
horizontal momentum of substeps 4 match substeps 0 to round-off (every
interior cell takes its fast update; the design's test 3, the seam-free form).

  python test_multirate_zero.py [cpu|cuda]
"""
import math
import os
import sys
import tempfile

import torch
import yaml

from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1, kIV2, kIV3

N1, N2, N3, NG = 8, 12, 12, 3
NSTEPS = 100
NSTEPS_CONS = 10
NSUB = 4
TOL_ZERO = 1.0e-13
TOL_CONS = 1.0e-13
MIN_ONE = 1.0e-9


def deck(nb2, nb3, substeps):
    d = {
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0., "x1max": 1.e3, "x2min": 0., "x2max": 2.e3,
                                "x3min": 0., "x3max": 2.e3},
                     "cells": {"nx1": N1, "nx2": N2, "nx3": N3, "nghost": NG}},
        "distribute": {"layout": "slab", "nb1": 1, "nb2": nb2, "nb3": nb3,
                       "blocks_per_process": nb2 * nb3},
        "dynamics": {"equation-of-state": {"type": "ideal-gas", "gammad": 1.4, "weight": 29.e-3,
                                           "density-floor": 1.e-10, "pressure-floor": 1.e-10,
                                           "limiter": False},
                     "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                                     "horizontal": {"type": "weno5", "scale": False, "shock": False}},
                     "riemann-solver": {"type": "lmars"}},
        "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting",
                                            "x2-inner": "periodic", "x2-outer": "periodic",
                                            "x3-inner": "periodic", "x3-outer": "periodic"}},
        "integration": {"type": "rk3s4", "cfl": 0.4, "implicit-scheme": 0, "nlim": -1,
                        "tlim": 1.e9},
    }
    if substeps is not None:
        d["integration"]["multirate"] = {"substeps": substeps}
    return d


def field(x1, x2, x3):
    # smooth, periodic in x2 and x3
    return (0.1 * torch.sin(2 * math.pi * x2 / 2.e3) + 0.07 * torch.cos(2 * math.pi * x3 / 2.e3)
            + 0.05 * torch.sin(2 * math.pi * (x2 + 2 * x3) / 2.e3))


def run(nb2, nb3, substeps, device, nsteps=NSTEPS):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(deck(nb2, nb3, substeps), f)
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
        w[kIDN] = 1.2 * (1. + field(X1, X2, X3))
        w[kIPR] = 1.e5 * (1. + 0.5 * field(X1, X3, X2))
        # a vertical velocity too, so the m1 row has a scale (reflecting walls)
        w[kIV1] = 2. * field(X1, X2, X3) * torch.sin(math.pi * X1 / 1.e3)
        w[kIV2] = 20. + 30. * field(X1, X2, X3)
        w[kIV3] = -10. + 30. * field(X1, X3, X2)
        mv.append({"hydro_w": w.to(dev)})
    mv, _ = mesh.initialize(mv)
    mesh.set_cycle(1)
    nstages = len(blocks[0].module("intg").stages)
    assert nstages == 4, nstages
    dt = 0.5 * mesh.max_time_step(mv)
    for _ in range(nsteps):
        for s in range(nstages):
            mesh.forward(mv, dt, s)
    return [v["hydro_u"].detach().cpu() for v in mv]


def row_errors(a, b):
    """per row: max over the interior of |a - b| over the row's own scale,
    the max over the interior of |b| (rev 7's per-row norm); the operator-zero
    path leaves Y_i to the control's combine, so this is 0 bitwise"""
    nrow = a[0].shape[0]
    num = [0.] * nrow
    den = [0.] * nrow
    for ua, ub in zip(a, b):
        for r in range(nrow):
            ia = ua[r, NG:-NG, NG:-NG, NG:-NG]
            ib = ub[r, NG:-NG, NG:-NG, NG:-NG]
            num[r] = max(num[r], float((ia - ib).abs().max()))
            den[r] = max(den[r], float(ib.abs().max()))
    return [n / d if d > 0 else 0. for n, d in zip(num, den)]


def totals(us):
    """total mass, energy and horizontal momentum over the interior (uniform
    cells), and the scales of the three"""
    tot = [0.] * 4
    scale = [0.] * 4
    for u in us:
        for k, r in enumerate((kIDN, kIPR, kIV2, kIV3)):
            i = u[r, NG:-NG, NG:-NG, NG:-NG]
            tot[k] += float(i.sum())
            scale[k] += float(i.abs().sum())
    return tot, scale


def check_conservation(dev):
    ref = run(2, 2, 0, dev, NSTEPS_CONS)
    arm = run(2, 2, NSUB, dev, NSTEPS_CONS)
    t0, s0 = totals(ref)
    t1, _ = totals(arm)
    err = [abs(a - b) / s for a, b, s in zip(t1, t0, s0)]
    ok = max(err) <= TOL_CONS
    print(f"M slab 2x2       substeps {NSUB} vs 0 over {NSTEPS_CONS} steps, total mass/energy/m2/m3 "
          f"rel change {['%.1e' % e for e in err]} {'ok' if ok else 'FAIL'}", flush=True)
    return int(not ok)


def check_refusal(dev):
    """a deck with Scalar-module tracers is refused: their transport rides on
    the hydro flux register, which never sees the fast mass flux"""
    d = deck(1, 1, 4)
    d["scalar"] = {"nvar": 1, "names": ["tracer"]}
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(d, f)
    f.close()
    try:
        Mesh(MeshOptions.from_yaml(f.name))
    except RuntimeError as err:
        ok = "Scalar-module" in str(err)
        print(f"M refusal      multirate with a passive scalar row: refused "
              f"({'the expected message' if ok else 'an unexpected message: ' + str(err)[:120]})", flush=True)
        return int(not ok)
    finally:
        os.unlink(f.name)
    print("M refusal      multirate with a passive scalar row: NOT refused", flush=True)
    return 1


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    torch.set_num_threads(1)
    fails = 0
    for name, (nb2, nb3) in (("slab 1 block", (1, 1)), ("slab 2x2", (2, 2))):
        ref = run(nb2, nb3, None, dev)
        zero = run(nb2, nb3, 0, dev)
        err0 = row_errors(zero, ref)
        ok0 = max(err0) <= TOL_ZERO
        print(f"M {name:13s} substeps 0 vs main: max rel per row {max(err0):.3e} "
              f"{'ok' if ok0 else 'FAIL'} rows {['%.1e' % e for e in err0]}", flush=True)
        fails += int(not ok0)
        if nb2 == 1:
            one = run(nb2, nb3, 1, dev)
            err1 = row_errors(one, ref)
            ok1 = max(err1) >= MIN_ONE
            print(f"M {name:13s} substeps 1 vs main: max rel per row {max(err1):.3e} "
                  f"{'differs' if ok1 else 'FAIL (identical to main: option not read)'}",
                  flush=True)
            fails += int(not ok1)
            finite = all(bool(torch.isfinite(u).all()) for u in one)
            print(f"M {name:13s} substeps 1 finite {finite}", flush=True)
            fails += int(not finite)
    fails += check_conservation(dev)
    fails += check_refusal(dev)
    print("PASSED" if fails == 0 else f"FAILED ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
