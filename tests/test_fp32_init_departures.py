#!/usr/bin/env python3
"""Lane 2 (perturbation form, FP32 storage), promise at t = 0: before any step,
the FP32 stored departures equal the FP64 key-on departures to within one FP32
ulp of the departure itself, not of the total. The Straka deck (one-species
ideal-moist gas, reference column, hllc) is initialized twice from the same
FP64 primitives, with `dynamics.perturbation: true` under `precision: float64`
and `precision: float32`; the stored rows rho' and E' and the derived theta'
and p' (totals rebuilt in FP64 from the stored departures and the FP64
reference) must agree cell by cell to within 1 ulp32(max |departure|) over the
deck. The maximum over the deck is the bound because a departure of zero (far
field) has a degenerate ulp, and because a stored rho'/E' rounding moves
theta' in every cell by the same absolute amount.

RED at f41baa46 (the initial totals were cast to FP32 before the reference
was subtracted): theta' 4.1e-5 K = 21 ulp, p' 8.2e-3 Pa = 1564 ulp.
GREEN at the fix (mesh: form the initial FP32 departures from the FP64
primitives): every row at 0.29 ulp on CPU and CUDA.

  python test_fp32_init_departures.py
"""
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR, kIV1  # noqa: E402
from cuda_build import build_has_cuda  # noqa: E402

RD = 8.31446261815324 / 29.0e-3
CP = 3.5 * RD
GAMMA = 1.4
EPS32 = float(torch.finfo(torch.float32).eps)
NG = 3


def make_case(device, precision, nx1=32, nx2=128):
    root = Path(HERE).resolve().parents[0]
    cfg = yaml.safe_load((root / "examples/straka.yaml").read_text())
    cfg["geometry"]["cells"].update(nx1=nx1, nx2=nx2)
    cfg["distribute"]["nb2"] = 1
    cfg["outputs"] = []
    # the one-species moist deck of the lane-2 gates (test_perturbation_no_cast)
    cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
    cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                       "cv_R": 2.5}]
    eos = cfg["dynamics"]["equation-of-state"]
    cfg["dynamics"]["equation-of-state"] = {
        "type": "ideal-moist", "limiter": eos.get("limiter", False),
        "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
    cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5, "potential-temperature": [300.0]}
    cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
    cfg["dynamics"].update({"perturbation": True, "precision": precision})
    cfg["integration"].update({"ncycle_out": 0, "execution": "eager", "execution-strict": False})
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(device)
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    temp = 300.0 - 9.8 * z / CP
    w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
    radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
    temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (RD * temp)
    ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)
    state, _ = block.initialize({"hydro_w": w, "scalar_r": ratio})
    return block, state


def departures(block, state):
    """the stored rows rho' and E', and theta' and p' from totals rebuilt in FP64"""
    u = state["hydro_u"].double()
    ref = dict(block.module("hydro").named_buffers())["ref.u0"].double()
    assert ref.dtype == torch.float64, ref.dtype
    r = ref.expand(2, *u.shape[1:])
    rho = u[kIDN] + r[0]
    energy = u[kIPR] + r[1]
    m = u[kIV1:kIV1 + 3]
    ke = 0.5 * (m * m).sum(0) / rho
    p = (GAMMA - 1.0) * (energy - ke)
    theta = p / (rho * RD) * (1.0e5 / p) ** (RD / CP)
    sl = (slice(None), slice(NG, -NG), slice(NG, -NG))
    return {"rho'": u[kIDN][sl], "E'": u[kIPR][sl], "theta'": (theta - 300.0)[sl],
            "p'": (p - (GAMMA - 1.0) * r[1])[sl]}


def check(device):
    b64, s64 = make_case(device, "float64")
    b32, s32 = make_case(device, "float32")
    assert s64["hydro_u"].dtype == torch.float64, s64["hydro_u"].dtype
    assert s32["hydro_u"].dtype == torch.float32, s32["hydro_u"].dtype
    d64, d32 = departures(b64, s64), departures(b32, s32)
    bad = []
    for name in ("rho'", "E'", "theta'", "p'"):
        scale = d64[name].abs().max().item()
        bound = EPS32 * scale  # one FP32 ulp of the largest departure
        diff = (d32[name].cpu() - d64[name].cpu()).abs().max().item()
        print(f"{device.type}: {name:6s} max|departure| {scale:.4e} max|FP32 - FP64| "
              f"{diff:.3e} = {diff / bound:.2f} ulp32(max)", flush=True)
        if diff > bound:
            bad.append((name, diff, bound, diff / bound))
    return bad


def main():
    devices = [torch.device("cpu")]
    if build_has_cuda():
        devices.append(torch.device("cuda"))
    bad = []
    for device in devices:
        bad += [(device.type,) + b for b in check(device)]
    if bad:
        for d, name, diff, bound, ulp in bad:
            print(f"FAIL {d}: {name} differs by {diff:.3e} > 1 ulp32(max) = {bound:.3e} "
                  f"({ulp:.1f} ulp)", flush=True)
        sys.exit(1)
    print("FP32 stored departures at t = 0 within 1 ulp32 of the departure on",
          ", ".join(d.type for d in devices))


if __name__ == "__main__":
    main()
