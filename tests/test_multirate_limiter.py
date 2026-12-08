#!/usr/bin/env python3
"""The multirate step keeps the limiter's retry signal (the step-2 delta
review of 603c57c6, Jiachen 1796712566): the coefficient freeze at stage 0
converts the conserved state to primitives, and that conversion limits its
input and books floor marks. It must not repair the live state or leave its
marks, or the step's own limiter finds nothing and check_redo no longer
requests the retry the control requests on the same input.

Deck: the periodic Cartesian slab of test_multirate_zero with the EOS
limiter on; after one clean step, one interior cell is put below the density
floor (the conserved limiter floors and marks it; a conversion that limits
its input repairs it first, which is the 603c57c6 defect) and, as a second
case, given a negative pressure (floored by the primitive limiter). After the
next step check_redo must read the same on the control and on the multirate
arm with substeps 0 (the operator-zero path is the control bitwise), and the
same on substeps 4 (whose stage states differ, but the cell is floored in its
stage 0 as well).

  python test_multirate_limiter.py [cpu|cuda]
"""
import math
import os
import sys
import tempfile

import torch
import yaml

import test_multirate_zero as tz

WATCHDOG_S = 600


def build(substeps, device):
    from snapy import Mesh, MeshOptions
    d = tz.deck(1, 1, substeps)
    d["dynamics"]["equation-of-state"]["limiter"] = True
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(d, f)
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


def redo_flag(substeps, device, variant):
    mesh, blocks, mv = build(substeps, device)
    dt = 0.5 * float(mesh.max_time_step(mv))
    for s in range(4):
        mesh.forward(mv, dt, s)
    flag_clean = int(mesh.check_redo(mv))
    u = mv[0]["hydro_u"]
    k, j, i = tz.NG + 2, tz.NG + 3, tz.NG + 1
    if variant == "density":
        # one interior cell below the density floor (1e-10 in the deck): the
        # conserved limiter floors it and marks; a conversion that limits its
        # input repairs it first and the mark is lost
        u[0, k, j, i] = 0.5e-10
        u[1:4, k, j, i] = 0.
    else:
        # one interior cell with a negative pressure: the primitive limiter
        # floors it and marks (the conversion does not repair this one)
        kin = 0.5 * (u[1, k, j, i] ** 2 + u[2, k, j, i] ** 2 + u[3, k, j, i] ** 2) / u[0, k, j, i]
        u[4, k, j, i] = 0.9 * kin
    for s in range(4):
        mesh.forward(mv, dt, s)
    return flag_clean, int(mesh.check_redo(mv))


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    ok = True
    for variant in ("density", "pressure"):
        flags = {}
        for name, substeps in (("control", None), ("substeps 0", 0), ("substeps 4", 4)):
            flags[name] = redo_flag(substeps, dev, variant)
            print(f"limiter: {variant} case, {name}: check_redo clean step {flags[name][0]}, "
                  f"after the floored cell {flags[name][1]}", flush=True)
        c = flags["control"]
        ok = ok and c[1] != 0 and all(f == c for f in flags.values())
    print("PASSED" if ok else "FAILED (the multirate arm does not request the retry the control requests)")
    faulthandler.cancel_dump_traceback_later()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
