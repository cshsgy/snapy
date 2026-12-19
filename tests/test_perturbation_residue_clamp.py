#!/usr/bin/env python3
"""R2-5 (happysky19/snapy#12): with dynamics.perturbation and FP32 storage, a
cell whose condensate is zero at a level where the FP64 reference column holds
condensate c_ref stores the departure fl32(-c_ref). Totalled in FP64 for the
phase step that is c_ref - fl32(c_ref): an O(1e-10) negative concentration in
about half such cells, which kintera's equilibrate kernel reports with a
printf per cell and clamps to zero. The call site clamps the FP64 departure at
-rho_ref first, so the reconstructed total is exactly zero there.

The deck is the reference-column fixture (dry + H2O + H2O(l), Bryan's
nucleation, a condensate-bearing reference) with FP32 storage and hllc, at
rest, with the reference's vapour profile and no condensate. The test checks
that the precondition holds (the stored FP32 departures total to a negative
H2O(l) in some cell), that one RK3 step prints no negative-concentration
warning (stdout captured at the file descriptor, so kintera's C printf and a
CUDA device printf are both seen), and that the stored rows stay FP32 and
finite. CPU, and CUDA when built.

  python test_perturbation_residue_clamp.py
"""
import ctypes
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR  # noqa: E402
from cuda_build import build_has_cuda  # noqa: E402

WARNING = "Negative concentration"


def make_case(device):
    os.environ["DEVICE"] = device.type
    os.environ["DEVICE_ID"] = "0"
    cfg = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
    cfg["dynamics"].update({"precision": "float32", "riemann-solver": {"type": "hllc"}})
    cfg["outputs"] = []
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(device)
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    rd, cp, g = 287.0, 1004.5, 9.8
    exner = 1.0 - g * z / (cp * 300.0)
    temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
    w[kIPR] = 1.0e5 * exner ** (cp / rd)
    w[kIDN] = w[kIPR] / (rd * temp)
    w[kICY] = 1.0e-2 - 9.0e-3 * (z / 6.4e3).clamp(0, 1)  # vapour; H2O(l) stays 0
    state, _ = block.initialize({"hydro_w": w})
    return block, state


def residue_totals(block, state):
    """the FP64 species totals the phase step forms, rho_ref + drho (interior)"""
    rows0 = dict(block.named_buffers())["hydro.ref.rows0"].double()
    u = state["hydro_u"]
    drho = torch.cat([u[kIDN].unsqueeze(0), u[kICY:]]).double()
    sl = (slice(None),) + tuple(block.part((0, 0, 0), False)[1:])
    return (rows0 + drho)[sl], rows0.expand_as(drho)[sl], drho[sl]


def captured_step(block, state, dt):
    """one RK3 step with fd 1 redirected; returns the text printed meanwhile"""
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    libc.fflush(None)
    saved = os.dup(1)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 1)
        try:
            for stage in range(len(block.intg.stages)):
                block.forward(state, dt, stage)
            redo = block.check_redo(state)
            if state["hydro_u"].is_cuda:
                torch.cuda.synchronize()
            libc.fflush(None)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        tmp.seek(0)
        return tmp.read().decode(errors="replace"), redo


def check(device):
    block, state = make_case(device)
    totals, rho_ref, drho = residue_totals(block, state)
    neg = int((totals < 0).sum())
    assert state["hydro_u"].dtype == torch.float32, state["hydro_u"].dtype
    assert neg > 0, "vacuous: no stored FP32 departure totals to a negative species density"
    # the call-site clamp's total is exactly zero in those cells (FP64)
    clamped = rho_ref + torch.maximum(drho, -rho_ref)
    assert bool((clamped[totals < 0] == 0).all())
    text, redo = captured_step(block, state, 0.2)
    warnings = text.count(WARNING)
    for k in ("hydro_u", "hydro_w"):
        assert state[k].dtype == torch.float32, (k, state[k].dtype)
        assert bool(state[k].isfinite().all()), k
    print(f"{device}: {neg} negative FP64 residue totals before the step; "
          f"{warnings} '{WARNING}' warning(s) in one RK3 step; check_redo {redo}", flush=True)
    return warnings


def main():
    bad = []
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if build_has_cuda() else [])
    for device in devices:
        if check(device):
            bad.append(str(device))
    if bad:
        print("RED: the phase step received negative residue totals on", bad, flush=True)
        sys.exit(1)
    print("GREEN", flush=True)


if __name__ == "__main__":
    main()
