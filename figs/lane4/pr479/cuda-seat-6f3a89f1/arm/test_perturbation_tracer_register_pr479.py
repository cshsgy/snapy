#!/usr/bin/env python3
"""The limited flux of an FP64 tracer must not be rounded to FP32.

With dynamics.perturbation and precision: float32 the flow is stored in FP32
and passive tracers in FP64. The positivity limiter scales down a cell's
outgoing tracer fluxes so that the cell cannot lose more tracer than it holds.
It stops 4096 FP64 rounding units short of emptying the cell. Rounding the
limited flux to FP32 can raise it by up to about 2^-24 of its size, far more
than that margin, and a nearly empty cell can then go negative. ScalarImpl
therefore stores the tracer's face fluxes in the tracer's own precision.

The test runs a small moist column (test_reference_column.yaml, 32x4 cells)
with a warm bubble, the HLLC solver, the limiter on and one tracer that is
zero outside the bubble. After every Runge-Kutta stage of STEPS steps, each
interior tracer value must be finite and not negative, and no step may be
rejected. The test also checks that the flow is stored in FP32 and the tracer
in FP64, so that it exercises the case above.

The test also requires the tracer's face fluxes to be stored in FP64. With
FP32 tracer fluxes it fails on that directly; how many values go negative, and
by how much, depends on the platform.

Limits: this is one small case on CPU. The tracer has an upper bound (BOUND)
but starts at no more than 0.75 of it; the test does not check that bound, nor
that the total amount of tracer is conserved.

  python test_perturbation_tracer_register.py
"""
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR  # noqa: E402

STEPS = 10
BOUND = 2.0e-3


def make_case():
    os.environ["DEVICE"] = "cpu"
    os.environ["DEVICE_ID"] = "0"
    cfg = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
    cfg["dynamics"].update({"precision": "float32",
                            "riemann-solver": {"type": "hllc"}})
    cfg["scalar"] = {"nvar": 1, "names": ["pulse"], "upper-bound": BOUND}
    cfg["outputs"] = []
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(torch.device("cpu"))
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    rd, cp, g = 287.0, 1004.5, 9.8
    exner = 1.0 - g * z / (cp * 300.0)
    temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
    r = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
    bubble = torch.where(r <= 1, torch.cos(0.5 * torch.pi * r) ** 2, 0.0)
    w[kIPR] = 1.0e5 * exner ** (cp / rd)
    w[kIDN] = w[kIPR] / (rd * (temp + bubble))
    w[kICY] = (1.0e-2 - 9.0e-3 * (z / 6.4e3).clamp(0, 1)) * (1.0 + 0.3 * bubble)
    pulse = torch.zeros_like(w[:1]) + BOUND * bubble
    state, _ = block.initialize({"hydro_w": w, "scalar_r": pulse})
    return block, state, cfg


def main():
    block, state, cfg = make_case()
    ng = cfg["geometry"]["cells"]["nghost"]
    nst = len(block.intg.stages)
    neg, smin = 0, float("inf")
    for _ in range(STEPS):
        dt = block.max_time_step(state)
        for st in range(nst):
            block.forward(state, dt, st)
            s = state["scalar_s"][..., ng:-ng, ng:-ng]
            assert bool(torch.isfinite(s).all())
            neg += int((s < 0).sum())
            smin = min(smin, float(s.min()))
        assert block.check_redo(state) == 0
    bufs = dict(block.named_buffers())
    reg = bufs["scalar.F1"].dtype
    print(f"key-on FP32: hydro_u {state['hydro_u'].dtype}, scalar_s "
          f"{state['scalar_s'].dtype}, tracer register {reg}, {STEPS} steps: "
          f"negative cell-stages {neg}, min s {smin:.3e}", flush=True)
    assert state["hydro_u"].dtype == torch.float32, state["hydro_u"].dtype
    assert state["scalar_s"].dtype == torch.float64, state["scalar_s"].dtype
    for name in ("scalar.F1", "scalar.F2"):  # the deck's two directions
        assert bufs[name].dtype == torch.float64, (
            f"the tracer face fluxes {name} are stored in {bufs[name].dtype}, "
            f"below the FP64 tracer")
    assert neg == 0, (
        f"{neg} negative tracer cell-stages (min s {smin:.3e}): the limited "
        f"tracer flux was rounded in a {reg} register below the FP64 tracer")


if __name__ == "__main__":
    main()
