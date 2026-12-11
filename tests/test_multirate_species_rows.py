#!/usr/bin/env python3
"""The multirate step's species rows take the control's Shu-Osher combination
(the m6b slab finding, Sihe 1796769750): the fast operator does not touch the
species, so before the fix their stage states were formed from the frozen
forcing form Y_i = u0 + c_i dt F_i, which sums the stage tendencies without
the limiter's intermediate repairs. In cells that a stage empties of
condensate the control's limiter zeroes the round-off negatives at every
stage end (<= 1e-15 of rho); the forcing form carries them from stage to
stage, dt-proportionally, until they cross the species mark tolerance, the
limiter marks the step and check_redo requests a retry the control never
requests. At a fixed dt that is a failed step (rc 3 on the m6b slab at
dt >= 0.9, rho 2, n 4).

Deck: a periodic Cartesian moist slab (ideal-moist, the m6b species set, no
reactions), at rest in the vertical, a horizontal wind, saturated-vapour
background and a condensate blob with cells outside it at exactly zero, the
EOS limiter on. One step of four stages at dt = mult * max_time_step on the
control, on substeps 0 (the operator-zero path, bitwise the control), on
substeps 4 (fast operator B) and on substeps 4 with the fb fast operator.
check_redo must read the same on all four at every mult, and the control
must be clean. With the species rows outside the combination (the parent of
the fix) substeps 4 reports a redo at every multiplier; with the tracer
correction's frozen face arrays narrowed for the B layout only, the fb arm
fails with a shape mismatch (its frozen faces are 1..N-1, the correction's
computable faces nghost..N-nghost).

  python test_multirate_species_rows.py [cpu|cuda]
"""
import math
import os
import sys
import tempfile

import torch
import yaml

WATCHDOG_S = 900
NG = 3
N1, N2, N3 = 16, 32, 8
MULTS = (1.0, 2.0, 3.0)

SPECIES = [
    {"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01}, "cv_R": 2.5},
    # no reactions: kintera registers the vapour and cloud rows from the phases
    {"name": "H2O", "composition": {"H": 2, "O": 1}, "cv_R": 2.5, "u0_R": 0.0,
     "phase": "gas"},
    {"name": "H2O(l)", "composition": {"H": 2, "O": 1}, "cv_R": 9.0, "u0_R": -3430.0,
     "phase": "liquid"},
    {"name": "H2O(l,p)", "composition": {"H": 2, "O": 1}, "cv_R": 9.0, "u0_R": -3430.0,
     "phase": "liquid"},
]


def deck(substeps):
    """substeps None: the control; an int: multirate with that many substeps;
    a dict: the multirate block as given"""
    d = {
        "reference-state": {"Tref": 0.0, "Pref": 1.e5},
        "species": SPECIES,
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0., "x1max": 1.e3, "x2min": 0., "x2max": 2.e3,
                                "x3min": 0., "x3max": 5.e2},
                     "cells": {"nx1": N1, "nx2": N2, "nx3": N3, "nghost": NG}},
        "distribute": {"layout": "slab", "nb1": 1, "nb2": 1, "nb3": 1, "blocks_per_process": 1},
        "dynamics": {"equation-of-state": {"type": "ideal-moist",
                                           "density-floor": 1.e-10, "pressure-floor": 1.e-10,
                                           "limiter": True},
                     "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                                     "horizontal": {"type": "weno5", "scale": False, "shock": False}},
                     "riemann-solver": {"type": "lmars"}},
        "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting",
                                            "x2-inner": "periodic", "x2-outer": "periodic",
                                            "x3-inner": "periodic", "x3-outer": "periodic"}},
        "integration": {"type": "rk3s4", "cfl": 0.4, "implicit-scheme": 0, "nlim": -1,
                        "tlim": 1.e9},
    }
    if isinstance(substeps, dict):
        d["integration"]["multirate"] = dict(substeps)
    elif substeps is not None:
        d["integration"]["multirate"] = {"substeps": substeps}
    return d


def modules(block):
    mods = dict(block.named_modules())
    eos = next(m for m in mods.values() if type(m).__name__ == "IdealMoist")
    return eos, mods["hydro.eos.thermo"]


def initial_state(block):
    """uniform T and rho, vapour everywhere, a condensate blob (H2O(l)) with
    exactly zero outside it, a horizontal wind that carries it"""
    from snapy import kICY, kIDN, kIPR, kIV2, kIV3

    eos, thermo = modules(block)
    buf = dict(block.named_buffers())
    u = buf["hydro.D"].clone().zero_()
    x1, x2, x3 = buf["coord.x1v"].to(u), buf["coord.x2v"].to(u), buf["coord.x3v"].to(u)
    X3, X2, X1 = torch.meshgrid(x3, x2, x1, indexing="ij")
    temp = torch.full_like(u[kIDN], 280.)
    rho = torch.full_like(u[kIDN], 1.2)
    y = torch.zeros_like(u[kICY:])
    y[0] = 0.01  # H2O vapour
    r2 = ((X2 - 7.e2) / 2.5e2) ** 2 + ((X1 - 5.e2) / 2.5e2) ** 2 + ((X3 - 2.5e2) / 1.5e2) ** 2
    blob = torch.clamp(1. - r2, min=0.)
    y[1] = 2.e-3 * blob  # H2O(l): zero outside the blob, exactly
    ie = thermo.compute("VT->U", [thermo.compute("DY->V", [rho, y]), temp])
    u[kIDN] = rho * (1. - y.sum(0))
    u[kICY:] = rho * y
    u[kIPR] = ie
    w = eos.compute("U->W", [u])
    w[kIV2] = 20. + 3. * torch.sin(2 * math.pi * X3 / 5.e2)
    w[kIV3] = 4. * torch.cos(2 * math.pi * X2 / 2.e3)
    return {"hydro_w": w}


def build(substeps, device):
    from snapy import Mesh, MeshOptions
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(deck(substeps), f)
    f.close()
    mesh = Mesh(MeshOptions.from_yaml(f.name))
    os.unlink(f.name)
    blocks = list(mesh.blocks)
    dev = torch.device(device)
    for b in blocks:
        b.to(dev, torch.float64)
    mv, _ = mesh.initialize([initial_state(b) for b in blocks])
    mesh.set_cycle(1)
    return mesh, blocks, mv


def one_step(substeps, device, mult):
    """check_redo after one step at dt = mult * max_time_step, and the most
    negative species row over the interior relative to the dry density"""
    from snapy import kICY, kIDN
    mesh, blocks, mv = build(substeps, device)
    dt = mult * float(mesh.max_time_step(mv))
    for s in range(4):
        mesh.forward(mv, dt, s)
    redo = int(mesh.check_redo(mv))
    neg = 0.
    for v in mv:
        u = v["hydro_u"].detach()
        inner = u[:, NG:-NG, NG:-NG, NG:-NG]
        rel = inner[kICY:] / inner[kIDN]
        neg = min(neg, float(rel.min()))
    return redo, neg, dt


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    ok = True
    for mult in MULTS:
        got = {}
        for name, substeps in (("control", None), ("substeps 0", 0), ("substeps 4", 4),
                               ("substeps 4 fb", {"substeps": 4, "fast-operator": "fb"})):
            redo, neg, dt = one_step(substeps, dev, mult)
            got[name] = redo
            print(f"species rows: dt = {mult:.1f} x max_time_step = {dt:.4f} s, {name}: "
                  f"check_redo {redo}, min species/rho_d {neg:.2e}", flush=True)
        c = got["control"]
        this = c == 0 and all(r == c for r in got.values())
        if not this:
            print(f"  -> at {mult:.1f} x: control {c}, substeps 0 {got['substeps 0']}, "
                  f"substeps 4 {got['substeps 4']}, substeps 4 fb {got['substeps 4 fb']}",
                  flush=True)
        ok = ok and this
    print("PASSED" if ok else
          "FAILED (the multirate arm's species rows request a retry the control does not)")
    faulthandler.cancel_dump_traceback_later()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
