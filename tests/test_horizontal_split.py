#!/usr/bin/env python3
"""Split-explicit horizontal acoustics (integration/multirate with
fast-operator fb): a horizontal pressure pulse at rest travels at the sound
speed when the multirate step integrates the horizontal acoustics with the
centred forward-backward operator in n substeps at a big step above the
acoustic limit, and the state matches the control's.

Deck: Cartesian slab at rest (ideal-moist dry air, HLLC, WENO5, rk3s4,
vertical implicit with zero gravity, 4 ghost rows), uniform rho and p with a
Gaussian pressure pulse along x2. Three runs to the same time T:
  control  dt = the deck's acoustic step, no key;
  default  the key with substeps 0: must be bitwise the control;
  split    dt = 3 x the acoustic step, multirate substeps 6 (dtau = half the
           acoustic step), fast-operator fb.
Checks: the right-moving pulse's centroid moves at c within 1 % of c T on the
split run; the split p' matches the control's to a relative L2 of SPLIT_TOL (0.05; measured 0.027);
the default run equals the control bitwise. Without the operator the key
fast-operator is unknown and the deck is refused (RED).

  python test_horizontal_split.py [cpu|cuda]
"""
import math
import os
import sys
import tempfile

import torch
import yaml

WATCHDOG_S = 900
NG = 4
N1, N2, N3 = 4, 128, 4
L1, L2, L3 = 2.e3, 3.2e4, 1.e3
RHO0, P0, DP, SIGMA = 1.2, 1.e5, 1.e3, 1.e3
N_CONTROL = 54          # control steps; the split run takes N_CONTROL / RATIO
RATIO, SUBSTEPS = 3, 6
SPEED_TOL, SPLIT_TOL = 0.01, 0.05


def deck(split):
    d = {
        "reference-state": {"Tref": 0.0, "Pref": 1.e5},
        "species": [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                     "cv_R": 2.5}],
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0., "x1max": L1, "x2min": 0., "x2max": L2,
                                "x3min": 0., "x3max": L3},
                     "cells": {"nx1": N1, "nx2": N2, "nx3": N3, "nghost": NG}},
        "distribute": {"layout": "slab", "nb1": 1, "nb2": 1, "nb3": 1, "blocks_per_process": 1},
        "dynamics": {"equation-of-state": {"type": "ideal-moist", "density-floor": 1.e-10,
                                           "pressure-floor": 1.e-10, "limiter": False},
                     "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                                     "horizontal": {"type": "weno5", "scale": False, "shock": False}},
                     "riemann-solver": {"type": "hllc"}},
        "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting",
                                            "x2-inner": "periodic", "x2-outer": "periodic",
                                            "x3-inner": "periodic", "x3-outer": "periodic"}},
        "forcing": {"const-gravity": {"grav1": 0.0}},
        "integration": {"type": "rk3s4", "cfl": 0.5, "implicit-scheme": 1, "nlim": -1,
                        "tlim": 1.e9},
    }
    if split is not None:
        d["integration"]["multirate"] = {"substeps": split, "fast-operator": "fb"}
    return d


def build(split, device):
    from snapy import Mesh, MeshOptions, kIDN, kIPR
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(deck(split), f)
    f.close()
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block = list(mesh.blocks)[0]
    block.to(torch.device(device), torch.float64)
    buf = dict(block.named_buffers())
    w = buf["hydro.D"].clone().zero_()
    x2 = buf["coord.x2v"].to(w).view(1, -1, 1)
    w[kIDN] = RHO0
    w[kIPR] = P0 + DP * torch.exp(-((x2 - 0.5 * L2) / SIGMA) ** 2)
    mv, _ = mesh.initialize([{"hydro_w": w}])
    mesh.set_cycle(1)
    eos = next(m for m in dict(block.named_modules()).values() if type(m).__name__ == "IdealMoist")
    c = float(eos.compute("WA->L", [w, eos.compute("W->A", [w])])[NG, NG, NG])
    return mesh, block, mv, c


def run(split, device, dt_mult, nsteps):
    mesh, block, mv, c = build(split, device)
    dt = dt_mult * float(mesh.max_time_step(mv))
    for _ in range(nsteps):
        for s in range(4):
            mesh.forward(mv, dt, s)
    u = mv[0]["hydro_u"].detach()
    from snapy import kIPR
    # p' along x2: the pressure from the conserved state (eos U->W), interior,
    # averaged over x1 and x3
    eos = next(m for m in dict(block.named_modules()).values() if type(m).__name__ == "IdealMoist")
    w = eos.compute("U->W", [u])
    p = w[kIPR, NG:-NG, NG:-NG, NG:-NG].mean(dim=(0, 2)) - P0
    x2 = dict(block.named_buffers())["coord.x2v"].to(p)[NG:-NG]
    return u, p, x2, c, dt * nsteps


def centroid_right(p, x2):
    """centroid of the positive part of p' on the right half of the domain"""
    m = (x2 > 0.5 * L2) & (p > 0)
    q = p[m]
    return float((x2[m] * q).sum() / q.sum())


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    failures = []
    u_c, p_c, x2, c, T = run(None, dev, 1.0, N_CONTROL)
    x_c = centroid_right(p_c, x2)
    print(f"split: control dt_a x {N_CONTROL} -> T {T:.3f} s, c {c:.2f} m/s, c T {c * T:.1f} m, "
          f"right centroid {x_c - 0.5 * L2:.1f} m from the source", flush=True)
    try:
        u_0, p_0, _, _, _ = run(0, dev, 1.0, N_CONTROL)
        if not torch.equal(u_0, u_c):
            failures.append("substeps 0 is not bitwise the control")
        print("split: substeps 0 bitwise the control:", torch.equal(u_0, u_c), flush=True)
        u_s, p_s, _, _, T_s = run(SUBSTEPS, dev, RATIO, N_CONTROL // RATIO)
        x_s = centroid_right(p_s, x2)
        speed_err = abs((x_s - 0.5 * L2) - c * T_s) / (c * T_s)
        l2 = float((p_s - p_c).norm() / p_c.norm())
        finite = bool(torch.isfinite(u_s).all())
        print(f"split: {RATIO} x dt_a, {SUBSTEPS} substeps, T {T_s:.3f} s: right centroid "
              f"{x_s - 0.5 * L2:.1f} m vs c T {c * T_s:.1f} m (error {speed_err * 100:.2f} %), "
              f"p' relative L2 vs control {l2:.4f}, finite {finite}", flush=True)
        if not finite:
            failures.append("split state is not finite")
        if speed_err > SPEED_TOL:
            failures.append(f"pulse speed off by {speed_err * 100:.2f} % (> {SPEED_TOL * 100:.0f} %)")
        if l2 > SPLIT_TOL:
            failures.append(f"split p' differs from the control by {l2:.4f} (> {SPLIT_TOL})")
    except RuntimeError as e:
        failures.append("the multirate fast-operator key is refused: " + str(e).splitlines()[0][:160])
    print("PASSED" if not failures else "FAILED: " + "; ".join(failures))
    faulthandler.cancel_dump_traceback_later()
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
