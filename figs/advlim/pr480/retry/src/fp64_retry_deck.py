#!/usr/bin/env python3
"""FP32 column solves that overflow, so FP64 solves those columns again.

A 12 x 12 x 26 periodic box of 1 cm cells holds sound waves (1 % in pressure).
Density and pressure are multiplied by SCALE. That leaves the FP64 dynamics
as they are, but the FP32 solve's right-hand side, du/dt, passes 3.4e38 in
the columns where the wave is strong. The waves move and decay, so the failed
columns change from stage to stage. A failure in the right-hand side can hit
one of a stage's two solves and not the other.

  python fp64_retry_deck.py --out a.pt                        # CPU, eager
  python fp64_retry_deck.py --device cuda --out b.pt
  python fp64_retry_deck.py --compare a.pt b.pt
"""

import argparse
import hashlib
import os
import tempfile

import torch
import yaml

N, NZ, DX, DZ, T0, AMP, RD, GRAV = 12, 26, 0.01, 0.00125, 250.0, 0.01, 287.0, 9.80616


def config(a, acoustic):
    sides = ("x2-inner", "x2-outer", "x3-inner", "x3-outer")
    weno = {"type": "weno5", "scale": False, "shock": False}
    return {
        "reference-state": {"Tref": 0.0, "Pref": 1.0e5},
        "species": [
            {
                "name": "dry",  # R = 287 J/(kg K)
                "composition": {"O": 0.4200039819342909, "N": 1.560014790041652, "Ar": 0.01},
                "cv_R": 2.5,
            }
        ],
        "geometry": {
            "type": "cartesian",
            "bounds": {
                "x1min": 0.0, "x1max": NZ * DZ,
                "x2min": 0.0, "x2max": N * DX,
                "x3min": 0.0, "x3max": N * DX,
            },
            "cells": {"nx1": NZ, "nx2": N, "nx3": N, "nghost": 3},
        },
        "distribute": {"layout": "slab", "verbose": False},
        "dynamics": {
            "precision": "float64",
            "acoustic-filter": acoustic,
            "equation-of-state": {"type": "ideal-moist", "limiter": False},
            "reconstruct": {"vertical": weno, "horizontal": dict(weno)},
            "riemann-solver": {"type": "hllc"},
        },
        "boundary-condition": {
            "external": {"x1-inner": "reflecting", "x1-outer": "reflecting"}
            | {s: "periodic" for s in sides}
        },
        "integration": {
            "type": "rk3",
            "cfl": a.cfl,
            "implicit-scheme": 9,
            "implicit-precision": "float32",
            "implicit-fallback-fp64": not a.no_fallback,
            "ncycle_out": 0,
            "execution": a.execution,
            "execution-strict": a.strict,
        },
        "forcing": {"const-gravity": {"grav1": -GRAV}},
    }


def start(a, acoustic):
    from snapy import Mesh, MeshOptions, kIDN, kIPR

    os.environ.update(DEVICE=a.device, DEVICE_ID="0")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(config(a, acoustic), f)
        f.flush()
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    block = mesh.blocks[0]
    block.to(torch.device(a.device))
    # build the state on the CPU, so that every device starts from equal bits
    z = block.module("coord").buffer("x1v").double().cpu()
    gen = torch.Generator().manual_seed(0)
    w = torch.zeros(block.module("hydro").buffer("D").shape, dtype=torch.float64)
    noise = torch.randn(w[0].shape[:2], generator=gen, dtype=torch.float64)[..., None]
    q = 1.0 + AMP * noise * torch.cos(torch.pi * z / (NZ * DZ))
    p = a.scale * 1.0e5 * torch.exp(-GRAV * z / (RD * T0))
    w[kIPR] = p * q
    w[kIDN] = p * q ** (1.0 / 1.4) / (RD * T0)
    state, _ = mesh.initialize([{"hydro_w": w.to(a.device)}])
    return mesh, state


def retried(mesh):
    """columns solved again in FP64 since the start, both solves together"""
    return int(mesh.blocks[0].module("hydro.icorr").buffer("fp64_fallbacks"))


def copy_into(mesh, state, other, other_state):
    """give the filter-off twin the state in the middle of a step"""
    mine = dict(mesh.blocks[0].named_buffers())
    for name, t in other.blocks[0].named_buffers():
        if name in mine and mine[name].shape == t.shape and t.numel():
            t.copy_(mine[name])
    for name, t in state[0].items():
        other_state[0][name].copy_(t)


def run(a):
    import snapy

    mesh, state = start(a, not a.filter_off)
    twin, twin_state = start(a, False) if a.split else (None, None)
    print("torch", torch.__version__, "device", a.device, "execution", a.execution,
          "filter", not a.filter_off, "scale", a.scale)
    cap = mesh.blocks[0].execution_capability(state[0])
    print("reasons to run eager:", cap["eager_reasons"] or "none")
    frames, counts = [], []
    for step in range(1, a.steps + 1):
        dt = float(mesh.max_time_step(state))
        mesh.set_cycle(step)
        row = []
        for stage in range(3):
            first = None
            if a.split:  # the filter comes after the first solve, so a twin
                # without it repeats that solve alone
                copy_into(mesh, state, twin, twin_state)
                twin.set_cycle(step)
                before = retried(twin)
                twin.forward(twin_state, dt, stage)
                first = retried(twin) - before
            before = retried(mesh)
            mesh.forward(state, dt, stage)
            total = retried(mesh) - before
            row.append(total if first is None else (first, total - first))
        redo = mesh.check_redo(state)
        u = state[0]["hydro_u"].detach().cpu().clone()
        frames.append(u)
        counts.append(row)
        print(f"step {step} dt {dt:.17g} redo {redo} finite {bool(torch.isfinite(u).all())} "
              f"{'(first, second)' if a.split else 'retried'} per stage {row} "
              f"sha256 {hashlib.sha256(u.numpy().tobytes()).hexdigest()[:16]}")
        if redo:
            break
    print("retried columns in total", retried(mesh), "of", a.steps * 3 * (1 if a.filter_off else 2) * N * N)
    print("execution report", dict(mesh.execution_report()))
    if a.out:
        torch.save({"u": torch.stack(frames), "counts": counts}, a.out)


def compare(x, y):
    x, y = torch.load(x), torch.load(y)
    u, v = x["u"], y["u"]
    print("counts equal", x["counts"] == y["counts"], "| values", u.numel(),
          "| different", int(u.ne(v).sum()), "| largest difference over variable maximum",
          [f"{float((u - v)[:, i].abs().max() / u[:, i].abs().max().clamp_min(1e-300)):.1e}"
           for i in range(u.shape[1])])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--execution", default="eager", choices=["eager", "cuda-graph"])
    p.add_argument("--strict", action="store_true", help="fail if a stage cannot be captured")
    p.add_argument("--filter-off", action="store_true")
    p.add_argument("--no-fallback", action="store_true", help="switch the FP64 retry off")
    p.add_argument("--split", action="store_true", help="count the two solves separately")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--scale", type=float, default=1.0e31)
    p.add_argument("--cfl", type=float, default=1.5)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    torch.set_num_threads(2)
    compare(*a.compare) if a.compare else run(a)
