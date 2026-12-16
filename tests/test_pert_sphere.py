#!/usr/bin/env python3
"""Lane 5 (perturbation form on the cubed sphere, #436; design note #419
"Lane 5 - cubed sphere"): one case per lane-5 promise.

The deck is six gnomonic-equiangle panels in one process (cubed-sphere layout),
a dry one-species ideal-moist gas, constant radial gravity and an isothermal
250 K reference column given in radius (dynamics/reference-column height is
x1 = r on this grid). With `dynamics.perturbation: true`, hydro_u stores the
departures rho', rho*u, E' about that column.

RED before lane 5: HydroImpl refuses the key on any non-Cartesian grid
("lane 1 covers Cartesian grids only; radial columns are lane 5"), so every
case that needs a key-on sphere block exits 1 and prints RED with the reason.

  python test_pert_sphere.py --case
      admission | reference | rest | seam | x1face | cache | gravity_work |
      total_sources

Case -> promise (#419 Lane 5):
  admission      L5.5  the key builds on gnomonic + cubed-sphere; each refusal
                       names its own reason (one-cell radial block, anomaly,
                       perturbation-flux, axial transport/exact, other layout)
  reference      L5.1  one FP64 global radial column, bitwise identical on all
                       six panels; FP64 C1 residual <= 1e-12 Pa/m
  rest           L5.2+L5.3  exact rest: zero tendency on every stage and zero
                       departures after 100 RK3 steps, FP32/FP64, LMARS/HLLC,
                       interpolation orders 2/4, CPU and CUDA (signed zero ok)
  seam           L5.3  lateral faces carry departures with the shared cell
                       reference: one FP32 step of a p' bubble on a panel edge
                       stays within 8 eps32 max|p'| of FP64 at the seam cells
                       (total-pressure companions would round at eps32*p_h)
  x1face         L5.3  x1 keeps p'* in its own face array: one FP32 step of a
                       horizontally uniform radial p' stays within
                       8 eps32 max|p'| of FP64 and leaves lateral velocity zero
  cache          L5.4  metric/rotation products are cast once from FP64: every
                       FP32 coord buffer `<name>_f32` equals `<name>`.float()
                       bitwise, for at least the four lateral metric factors
  gravity_work   L5.2 energy  the face-mass work with A1*F: sum((E' + rho' Phi_c) V)
                       is conserved to round-off over 10 FP64 steps
  total_sources  L5.2 table  centrifugal, x1 mass source and Coriolis act on
                       totals: the key-on FP64 momentum tendency equals the
                       key-off one on the same total state within 1e-9 of its max
"""
import argparse
import copy
import os
import sys
import tempfile

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1, kIV2, kIV3  # noqa: E402

R0 = 6.371e6
DEPTH = 2.4e4
GRAV = 9.8
T0 = 250.0
RD = 8.31446261815324 / 29.0e-3
EPS32 = 2.0 ** -23

BASE = {
    "reference-state": {"Tref": 0.0, "Pref": 1.0e5},
    "species": [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                 "cv_R": 2.5}],
    "geometry": {
        "type": "gnomonic-equiangle",
        "bounds": {"x1min": R0, "x1max": R0 + DEPTH, "x2min_pi": -0.25,
                   "x2max_pi": 0.25, "x3min_pi": -0.25, "x3max_pi": 0.25},
        "cells": {"nx1": 8, "nx2": 8, "nx3": 8, "nghost": 3},
    },
    "distribute": {"layout": "cubed-sphere", "nb2": 1, "nb3": 1,
                   "blocks_per_process": 6, "verbose": False},
    "dynamics": {
        "perturbation": True,
        "reference-column": {"pressure": 1.0e5, "height": [R0, R0 + DEPTH],
                             "temperature": [T0, T0]},
        "equation-of-state": {"type": "ideal-moist", "limiter": False,
                              "density-floor": 1.0e-10, "pressure-floor": 1.0e-10},
        "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                        "horizontal": {"type": "weno5", "scale": False, "shock": False}},
        "riemann-solver": {"type": "hllc"},
    },
    "boundary-condition": {"external": {
        "x1-inner": "reflecting", "x1-outer": "reflecting", "x2-inner": "custom",
        "x2-outer": "custom", "x3-inner": "custom", "x3-outer": "custom"}},
    "integration": {"type": "rk3", "cfl": 0.5, "implicit-scheme": 0,
                    "nlim": -1, "tlim": 1.0e12, "ncycle_out": 0},
    "forcing": {"const-gravity": {"grav1": -GRAV}},
}


def red(msg):
    print("RED:", msg, flush=True)
    sys.exit(1)


def deck(**edits):
    cfg = copy.deepcopy(BASE)
    for path, value in edits.items():
        node = cfg
        keys = path.split("/")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        if value is None:
            node.pop(keys[-1], None)
        else:
            node[keys[-1]] = value
    return cfg


def build(cfg, device="cpu"):
    os.environ["DEVICE"] = device
    os.environ["DEVICE_ID"] = "0"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                     dir=os.getcwd()) as f:
        yaml.safe_dump(cfg, f)
    try:
        return Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)


def build_or_red(cfg, device="cpu", what="the key-on sphere deck"):
    try:
        mesh = build(cfg, device)
    except Exception as exc:  # RED until lane 5 admits the key on the sphere
        red(f"{what} cannot be built: {str(exc).splitlines()[0]}")
    return mesh


def buf(block, name):
    return dict(block.named_buffers())[name]


def coord(block):
    return block.module("coord")


def rest_state(mesh, perturb=None):
    """the reference column at rest on every block; perturb(block, w) may add a
    departure to the primitive rows before initialize"""
    state = []
    for block in mesh.blocks:
        cells = buf(block, "hydro.ref.column_cells").double()  # rho, p, T, y...
        w = buf(block, "hydro.D").double().clone().zero_()
        w[kIDN] = cells[0].view(1, 1, -1)
        w[kIPR] = cells[1].view(1, 1, -1)
        if perturb:
            perturb(block, w)
        state.append({"hydro_w": w})
    state, _ = mesh.initialize(state)
    return state


def step(mesh, state, dt, on_stage=None):
    nst = len(mesh.blocks[0].module("intg").stages)
    for s in range(nst):
        mesh.forward(state, dt, s)
        if on_stage:
            on_stage(s)
    assert mesh.check_redo(state) == 0


NG = BASE["geometry"]["cells"]["nghost"]


def interior(block, t):
    """the (k, j, i) interior of a cell array with nghost ghosts on each side"""
    return t[..., NG:-NG, NG:-NG, NG:-NG]


# --------------------------------------------------------------------------
def case_admission():
    build_or_red(deck(), what="gnomonic + cubed-sphere with the key")
    refusals = {
        "nx1": deck(**{"geometry/cells/nx1": 1}),
        "anomaly": deck(**{"dynamics/anomaly": True}),
        "perturbation-flux": deck(**{"dynamics/perturbation-flux": True}),
        "conserve-axial-momentum (transport)":
            deck(**{"dynamics/conserve-axial-momentum": "transport"}),
        "conserve-axial-momentum (exact)":
            deck(**{"dynamics/conserve-axial-momentum": "exact"}),
        "cubed-sphere": deck(**{"distribute/layout": "slab",
                                "distribute/blocks_per_process": 1}),
    }
    bad = []
    for reason, cfg in refusals.items():
        word = reason.split(" ")[0]
        try:
            build(cfg)
            bad.append(f"{reason}: built, expected a refusal")
        except Exception as exc:
            msg = str(exc)
            if "lane 1 covers Cartesian" in msg or word not in msg:
                bad.append(f"{reason}: refusal does not name it: {msg.splitlines()[0]}")
    if bad:
        red("; ".join(bad))
    print("admission and the named refusals hold")


def case_reference():
    mesh = build_or_red(deck())
    cells = [buf(b, "hydro.ref.column_cells") for b in mesh.blocks]
    faces = [buf(b, "hydro.ref.column_faces") for b in mesh.blocks]
    for n in range(1, 6):
        assert torch.equal(cells[n], cells[0]) and torch.equal(faces[n], faces[0]), n
    b = mesh.blocks[0]
    dx = buf(b, "coord.dx1f").double()
    il, iu = NG, dx.numel() - NG
    pf = faces[0].double()
    rho = cells[0][0].double()
    nc = rho.numel()
    res = ((pf[1:nc + 1] - pf[:nc]) / dx[:nc] + GRAV * rho)[il:iu].abs().max().item()
    assert res <= 1.0e-12, f"C1 residual {res:.3e} Pa/m"
    print(f"shared column bitwise on 6 panels; C1 residual {res:.3e} Pa/m")


def case_rest():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    combos = [("float64", "hllc", 2), ("float32", "hllc", 2),
              ("float64", "lmars", 2), ("float32", "lmars", 4)]
    for device in devices:
        for prec, rs, order in combos:
            cfg = deck(**{"dynamics/precision": prec,
                          "dynamics/riemann-solver/type": rs,
                          "geometry/cells/interp_order": order})
            mesh = build_or_red(cfg, device, f"rest deck {device}/{prec}/{rs}/o{order}")
            state = rest_state(mesh)

            def zero_tendency(s):
                for b in mesh.blocks:
                    d = buf(b, "hydro.D")
                    assert torch.count_nonzero(d) == 0, (device, prec, rs, order, s)

            for _ in range(100):
                step(mesh, state, 10.0, zero_tendency)
            for v in state:
                assert torch.count_nonzero(v["hydro_u"]) == 0, (device, prec, rs, order)
            print(f"exact rest {device} {prec} {rs} order {order}: 100 steps")


def bubble_runs(perturb, steps=1, dt=5.0):
    out = {}
    for prec in ("float64", "float32"):
        mesh = build_or_red(deck(**{"dynamics/precision": prec}), what=f"{prec} deck")
        state = rest_state(mesh, perturb)
        for _ in range(steps):
            step(mesh, state, dt)
        out[prec] = (mesh, state)
    return out


def pressure_departure(mesh, state):
    """p' = total primitive pressure minus the column's cell pressure"""
    out = []
    for b, v in zip(mesh.blocks, state):
        p_h = buf(b, "hydro.ref.column_cells")[1].double().view(1, 1, -1)
        out.append(interior(b, v["hydro_w"][kIPR].double() - p_h))
    return out


def case_seam():
    amp = 100.0

    def edge_bubble(block, w):
        a = buf(block, "coord.x2v").double().view(1, -1, 1)
        w[kIPR] += amp * torch.exp(-((a - 0.25 * torch.pi) / 0.1) ** 2)
        w[kIDN] = w[kIPR] / (RD * T0)

    runs = bubble_runs(edge_bubble)
    p64 = pressure_departure(*runs["float64"])
    p32 = pressure_departure(*runs["float32"])
    pmax = max(p.abs().max().item() for p in p64)
    worst = 0.0
    for a, b in zip(p64, p32):
        e = (a - b)
        # (k, j, i) interior: the seam cells are the first and last two
        # columns along each panel direction
        worst = max(worst, e[:2].abs().max().item(), e[-2:].abs().max().item(),
                    e[:, :2].abs().max().item(), e[:, -2:].abs().max().item())
    bound = 8 * EPS32 * pmax
    assert worst <= bound, f"seam cells: |p'32 - p'64| {worst:.3e} > {bound:.3e} Pa"
    print(f"seam cells within 8 eps32 max|p'|: {worst:.3e} <= {bound:.3e} Pa")


def case_x1face():
    amp = 100.0

    def radial(block, w):
        r = buf(block, "coord.x1v").double().view(1, 1, -1)
        w[kIPR] += amp * torch.sin(torch.pi * (r - R0) / DEPTH)
        w[kIDN] = w[kIPR] / (RD * T0)

    runs = bubble_runs(radial)
    p64 = pressure_departure(*runs["float64"])
    p32 = pressure_departure(*runs["float32"])
    pmax = max(p.abs().max().item() for p in p64)
    worst = max((a - b).abs().max().item() for a, b in zip(p64, p32))
    bound = 8 * EPS32 * pmax
    assert worst <= bound, f"|p'32 - p'64| {worst:.3e} > {bound:.3e} Pa"
    lat = max(v["hydro_w"][kIV2:kIV3 + 1].abs().max().item() for v in runs["float32"][1])
    assert lat == 0.0, f"lateral velocity {lat:.3e} m/s from a horizontally uniform p'"
    print(f"x1 p'*: {worst:.3e} <= {bound:.3e} Pa; lateral velocity zero")


def case_cache():
    mesh = build_or_red(deck(**{"dynamics/precision": "float32"}))
    names = dict(mesh.blocks[0].named_buffers())
    need = ["coord.x_ov_rD_kji", "coord.y_ov_rC_kji", "coord.cosine_cell_kj",
            "coord.sine_cell_kj"]
    missing = [n for n in need if n + "_f32" not in names]
    if missing:
        red("no cast-once FP32 copy for: " + ", ".join(missing))
    for n, t in names.items():
        if n.endswith("_f32") and n[:-4] in names:
            assert torch.equal(t, names[n[:-4]].float()), n
    print("metric cache: every FP32 copy equals its FP64 source cast once")


def case_gravity_work():
    def lift(block, w):
        r = buf(block, "coord.x1v").double().view(1, 1, -1)
        w[kIV1] = 0.5 * torch.sin(torch.pi * (r - R0) / DEPTH)

    mesh = build_or_red(deck())
    state = rest_state(mesh, lift)

    def budget():
        tot = 0.0
        for b, v in zip(mesh.blocks, state):
            u = v["hydro_u"].double()
            vol = coord(b).cell_volume().double()
            phi = GRAV * buf(b, "coord.x1v").double().view(1, 1, -1)
            tot += interior(b, (u[kIPR] + u[kIDN] * phi) * vol).sum().item()
        return tot

    e0 = budget()
    for _ in range(10):
        step(mesh, state, 5.0)
    drift = abs(budget() - e0) / max(abs(e0), 1.0)
    assert drift <= 1.0e-12, f"sum((E' + rho' Phi) V) drift {drift:.3e}"
    print(f"face-mass work: energy budget drift {drift:.3e}")


def case_total_sources():
    coriolis = {"type": "xyz", "traditional": True, "omega1": 7.29212e-5}
    tend = {}
    for key in (False, True):
        cfg = deck(**{"forcing/coriolis": coriolis})
        if not key:
            cfg["dynamics"].pop("perturbation")
            cfg["dynamics"].pop("reference-column")
        mesh = build_or_red(cfg, what=f"key {'on' if key else 'off'} deck")

        def wind(block, w):
            w[kIV2] = 20.0
            w[kIV3] = -10.0
            w[kIV1] = 0.1

        if key:
            state = rest_state(mesh, wind)
        else:
            ref = build_or_red(deck(), what="key-on reference deck")
            state = []
            for b, rb in zip(mesh.blocks, ref.blocks):
                cells = buf(rb, "hydro.ref.column_cells").double()
                w = buf(b, "hydro.D").double().clone().zero_()
                w[kIDN] = cells[0].view(1, 1, -1)
                w[kIPR] = cells[1].view(1, 1, -1)
                wind(b, w)
                state.append({"hydro_w": w})
            state, _ = mesh.initialize(state)
        mesh.forward(state, 1.0, 0)
        tend[key] = [buf(b, "hydro.D")[kIV1:kIV3 + 1].double().clone() for b in mesh.blocks]
    scale = max(t.abs().max().item() for t in tend[False])
    diff = max((a - b).abs().max().item() for a, b in zip(tend[False], tend[True]))
    assert diff <= 1.0e-9 * scale, f"momentum tendency key on vs off {diff:.3e} (max {scale:.3e})"
    print(f"total-momentum sources: {diff:.3e} <= 1e-9 * {scale:.3e}")


CASES = {f.__name__[5:]: f for f in [case_admission, case_reference, case_rest,
                                     case_seam, case_x1face, case_cache,
                                     case_gravity_work, case_total_sources]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    CASES[ap.parse_args().case]()
