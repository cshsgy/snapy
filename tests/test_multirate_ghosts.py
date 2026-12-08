#!/usr/bin/env python3
"""Ghost validity of the multirate fast operator (design delta r3, section 7,
test 8): one forward-backward substep on the six-panel sphere with one block
per panel against the same substep with every panel split into 2 x 2 blocks
(a block with corner ghosts in both directions, panel seams split between
blocks), the seeded perturbation placed at a cube corner where three panels
meet and a block's corner ghosts come from two different neighbours. The
interior of the perturbation after the substep must agree bitwise: the rows
each exchange refreshes come from the same cells in the same order (the
corner-ghost hypothesis of section 8 would show here as a difference on the
seam rows of the split run).

Base state: an isothermal hydrostatic column with a warm bubble on panel 0
(non-uniform frozen coefficients); perturbation: a density and energy bump
at the corner shared by panels 0, 3 and 4, momentum rows zero.

  python test_multirate_ghosts.py [cpu|cuda]
"""
import faulthandler
import math
import os
import sys
import tempfile

import torch
import yaml

NX1, NX, NG = 6, 16, 3
TAU = 20.0  # s, one substep of the fast operator
WATCHDOG_S = 600


def deck(nb, nx=NX):
    return {
        "reference-state": {"Tref": 0.0, "Pref": 1.0e5},
        "species": [{"name": "dry",
                     "composition": {"O": 0.4200039819342909, "N": 1.560014790041652, "Ar": 0.01},
                     "cv_R": 2.5}],
        "geometry": {"type": "gnomonic-equiangle",
                     "bounds": {"x1min": 6.371e6, "x1max": 6.381e6,
                                "x2min_pi": -0.25, "x2max_pi": 0.25, "x3min_pi": -0.25, "x3max_pi": 0.25},
                     "cells": {"nx1": NX1, "nx2": nx, "nx3": nx, "nghost": NG}},
        "distribute": {"layout": "cubed-sphere", "nb2": nb, "nb3": nb,
                       "blocks_per_process": 6 * nb * nb, "verbose": False},
        "dynamics": {"precision": "float64",
                     "equation-of-state": {"type": "ideal-moist", "limiter": False,
                                           "density-floor": 1.0e-10, "pressure-floor": 1.0e-10},
                     "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                                     "horizontal": {"type": "weno5", "scale": False, "shock": False}},
                     "riemann-solver": {"type": "hllc"}},
        "forcing": {"const-gravity": {"grav1": -9.8}},
        "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting",
                                            "x2-inner": "custom", "x2-outer": "custom",
                                            "x3-inner": "custom", "x3-outer": "custom"}},
        "integration": {"type": "rk3s4", "cfl": 0.5, "implicit-scheme": 1, "nlim": -1,
                        "tlim": 1.0e30, "multirate": {"substeps": 4}},
    }


def panel_of(blk, index):
    layout = blk.get_layout()
    try:
        r = layout.options.rank()
    except AttributeError:
        r = index
    return layout.loc_of(r)[2]


def build(nb, device, nx=NX):
    from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1, kIV2, kIV3
    os.environ["DEVICE"] = device
    os.environ["DEVICE_ID"] = "0"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(deck(nb, nx), f)
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    blocks = list(mesh.blocks)
    dev = torch.device(device)
    mv = []
    rd, t0, p0 = 287.0, 280.0, 1.0e5
    for i, blk in enumerate(blocks):
        blk.to(dev, torch.float64)
        bufs = dict(blk.named_buffers())
        w = bufs["hydro.D"].detach().clone().zero_()
        x1v = bufs["coord.x1v"].double()
        z = (x1v - 6.371e6).view(1, 1, -1)
        x2v, x3v = bufs["coord.x2v"].double().cpu(), bufs["coord.x3v"].double().cpu()
        X3, X2 = torch.meshgrid(x3v, x2v, indexing="ij")
        bump = 3.0e-3 * torch.exp(-((X2 / 0.3) ** 2 + (X3 / 0.3) ** 2) / 2.) if panel_of(blk, i) == 0 \
            else torch.zeros_like(X2)
        p = p0 * torch.exp(-9.8 * z / (rd * t0))
        w[kIPR] = p.expand_as(w[kIPR])
        w[kIDN] = (p / (rd * t0)).expand_as(w[kIDN]) * (1. - bump.unsqueeze(-1).to(dev))
        w[kIV1] = 0.
        w[kIV2] = 0.
        w[kIV3] = 0.
        mv.append({"hydro_w": w})
    mv, _ = mesh.initialize(mv)
    return mesh, blocks, mv


def seed(blk, index, like):
    """delta rho and delta E bumps at the cube corner (alpha, beta) = (pi/4,
    pi/4) of panel 0 (shared with its +x2 and +x3 neighbours), seen from
    every panel through the global Cartesian position of the cell"""
    bufs = dict(blk.named_buffers())
    x2v, x3v = bufs["coord.x2v"].double().cpu(), bufs["coord.x3v"].double().cpu()
    X3, X2 = torch.meshgrid(x3v, x2v, indexing="ij")
    # local gnomonic point of each cell on this panel -> global unit vector;
    # the corner (pi/4, pi/4) of panel 0 is the unit vector (1, 1, 1)/sqrt(3)
    # in panel 0's frame; the dot product with each panel's own corner
    # direction is panel-independent, so seed by the angular distance to the
    # nearest cube corner of this panel (every cube corner is equivalent for
    # the test's purpose: a region where three panels meet)
    d = torch.sqrt((X2.abs() - math.pi / 4) ** 2 + (X3.abs() - math.pi / 4) ** 2)
    bump = torch.exp(-(d / 0.15) ** 2 / 2.)
    e = torch.zeros_like(like)
    e[0] = (1.0e-3 * bump).unsqueeze(-1).to(like.device)
    e[4] = (1.0e-3 * 2.5e5 * bump).unsqueeze(-1).to(like.device)
    return e


def offsets(blk, panel_blk):
    """this block's interior offset inside its panel from the coordinates"""
    b = dict(blk.named_buffers())
    p = dict(panel_blk.named_buffers())
    c = blk.module("coord")
    pc = panel_blk.module("coord")
    o2 = int((p["coord.x2v"].double().cpu() - float(b["coord.x2v"][c.jl()])).abs().argmin()) - pc.jl()
    o3 = int((p["coord.x3v"].double().cpu() - float(b["coord.x3v"][c.kl()])).abs().argmin()) - pc.kl()
    return o2, o3


def eos_of(blk):
    for _, m in blk.named_modules():
        if type(m).__name__ in ("IdealMoist", "IdealGas", "MoistMixture"):
            return m
    raise RuntimeError("no EOS module on the block")


def interior(blk, t):
    c = blk.module("coord")
    return t[..., c.kl():c.ku() + 1, c.jl():c.ju() + 1, c.il():c.iu() + 1]


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    # one block per panel
    mesh1, b1, v1 = build(1, dev)
    mesh1.multirate_begin(v1)
    e1 = [seed(blk, i, v["hydro_u"]) for i, (blk, v) in enumerate(zip(b1, v1))]
    mesh1.multirate_exchange(e1)  # the seed's ghosts, as inside the step
    mesh1.multirate_substep(e1, TAU)
    # 2 x 2 blocks per panel (the blocks run on the mesh's workers: a
    # block's exchange takes from peers that must have posted)
    mesh2, b2, v2 = build(2, dev)
    mesh2.multirate_begin(v2)
    e2 = [seed(blk, i, v["hydro_u"]) for i, (blk, v) in enumerate(zip(b2, v2))]
    mesh2.multirate_exchange(e2)
    mesh2.multirate_substep(e2, TAU)
    panel1 = {panel_of(blk, i): (blk, e) for i, (blk, e) in enumerate(zip(b1, e1))}
    worst = 0.
    worst_row = None
    nonzero = 0.
    for i, (blk, e) in enumerate(zip(b2, e2)):
        pblk, pe = panel1[panel_of(blk, i)]
        o2, o3 = offsets(blk, pblk)
        c = blk.module("coord")
        n2, n3 = c.ju() - c.jl() + 1, c.ku() - c.kl() + 1
        ref = interior(pblk, pe)[:, o3:o3 + n3, o2:o2 + n2, :]
        got = interior(blk, e)
        diff = (got - ref).abs()
        nonzero = max(nonzero, float(ref.abs().max()))
        m = float(diff.max())
        if m > worst:
            worst = m
            worst_row = int(diff.flatten(1).max(dim=1).values.argmax())
    print(f"ghosts: one block per panel vs 2x2 blocks per panel after one substep of {TAU} s: "
          f"max |diff| {worst:.3e} (row {worst_row}), perturbation scale {nonzero:.3e}", flush=True)
    ok = worst == 0.
    print("PASSED" if ok else "FAILED")
    faulthandler.cancel_dump_traceback_later()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
