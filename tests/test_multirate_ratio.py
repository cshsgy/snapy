#!/usr/bin/env python3
"""The horizontal multirate step at n = 1: the splitting term's order.

With one substep per unit stage abscissa the multirate stage differs from the
explicit rk3s4 stage by the splitting term c_i dt L(u0 - Ybar_i) and the
forward-backward coupling, both O(dt^2) per step (design delta r3, section 1
and section 7, test 2 and check (i-b)). At a fixed dt pair dt_c/8 and dt_c/16
(the control's step dt_c, so the per-substep Courant number is well inside
the forward-backward limit) the error against main, measured as max over rows
of max_interior |Y - Y_main| / max_interior |Y_main|, must fall by a factor in
[3.5, 4.5] after one step and in [1.7, 2.3] over a window of the same
simulated time (20 steps at dt_c/8 against 40 at dt_c/16).

Deck: the periodic Cartesian slab of test_multirate_zero.py (one block).

  python test_multirate_ratio.py [cpu|cuda]
"""
import sys

import torch

from test_multirate_zero import deck, field, row_errors, NG  # noqa: F401

import math
import os
import tempfile

import yaml

from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1, kIV2, kIV3

ONE_STEP = (3.5, 4.5)
WINDOW = (1.7, 2.3)


def setup(substeps, device):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(deck(1, 1, substeps), f)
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
        # a smooth state with wind and a 1e-3 acoustic seed along x2
        seed = 1.e-3 * torch.sin(2 * math.pi * 4 * X2 / 2.e3)
        w[kIDN] = 1.2 * (1. + 0.1 * field(X1, X2, X3))
        w[kIPR] = 1.e5 * (1. + 0.05 * field(X1, X3, X2) + seed)
        # a vertical velocity too, so the m1 row has a scale of its own under
        # the per-row norm (a row that is zero up to round-off reads as noise)
        w[kIV1] = 2. * field(X1, X2, X3) * torch.sin(math.pi * X1 / 1.e3)
        w[kIV2] = 20. + 5. * field(X1, X2, X3) + 340. * seed
        w[kIV3] = -10. + 5. * field(X1, X3, X2)
        mv.append({"hydro_w": w.to(dev)})
    mv, _ = mesh.initialize(mv)
    mesh.set_cycle(1)
    return mesh, mv


def advance(mesh, mv, dt, nsteps):
    nstages = len(list(mesh.blocks)[0].module("intg").stages)
    out = []
    for n in range(nsteps):
        for s in range(nstages):
            mesh.forward(mv, dt, s)
        if n == 0:
            out.append([v["hydro_u"].detach().cpu().clone() for v in mv])
    out.append([v["hydro_u"].detach().cpu().clone() for v in mv])
    return out  # after one step, at the window end


def errors(device, dt, nsteps):
    mesh_m, mv_m = setup(None, device)
    mesh_1, mv_1 = setup(1, device)
    main = advance(mesh_m, mv_m, dt, nsteps)
    one = advance(mesh_1, mv_1, dt, nsteps)
    return [max(row_errors(a, b)) for a, b in zip(one, main)]


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    torch.set_num_threads(1)
    mesh, mv = setup(None, dev)
    dt_c = float(mesh.max_time_step(mv))
    del mesh, mv
    e8 = errors(dev, dt_c / 8, 20)
    e16 = errors(dev, dt_c / 16, 40)
    r1 = e8[0] / e16[0]
    rw = e8[1] / e16[1]
    print(f"M n=1 vs main at dt_c/8: one step {e8[0]:.3e}, window {e8[1]:.3e}; "
          f"at dt_c/16: {e16[0]:.3e}, {e16[1]:.3e}", flush=True)
    print(f"M ratios: one step {r1:.3f} (expect {ONE_STEP}), window {rw:.3f} (expect {WINDOW})",
          flush=True)
    ok = ONE_STEP[0] <= r1 <= ONE_STEP[1] and WINDOW[0] <= rw <= WINDOW[1]
    ok = ok and e8[0] > 0. and e16[0] > 0.
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
