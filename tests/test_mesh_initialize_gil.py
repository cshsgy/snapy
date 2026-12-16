#!/usr/bin/env python3
"""Mesh.initialize must not deadlock on the GIL for a multi-block FP32
perturbation mesh.

The binding called MeshImpl::initialize with the GIL held. run_block_jobs then
runs MeshBlock::initialize on the block workers, and with `precision: float32`
and `dynamics.perturbation: true` finalize_initialization replaces the
Python-owned hydro_w with the FP32 store. The worker's decref waits for the GIL
the binding thread holds, and Mesh.initialize never returns.

The smallest case: a 2-block (nb2 = 2) Cartesian Straka deck, one-species
ideal-moist with hllc, key on, FP32, 16x16 cells per block. Each arm runs in a
child process under a hard timeout, so a hang fails this test with a message
instead of hanging CI. The child runs Mesh.initialize and one full step. CPU
always; CUDA too when the build has it.

  python test_mesh_initialize_gil.py [--timeout 90]
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
RD = 8.31446261815324 / 29.0e-3
CP = 3.5 * RD
BLOCKS = 2


def child(device):
    os.environ["DEVICE"] = device
    os.environ["DEVICE_ID"] = "0"
    import torch
    import yaml
    from snapy import Mesh, MeshOptions, kIDN, kIPR

    root = Path(HERE).resolve().parents[0]
    cfg = yaml.safe_load((root / "examples/straka.yaml").read_text())
    cfg["geometry"]["cells"].update(nx1=16, nx2=16 * BLOCKS)
    cfg["geometry"]["bounds"]["x2max"] = 1.6e3 * BLOCKS
    cfg["distribute"].update(nb2=BLOCKS, nb3=1, blocks_per_process=BLOCKS)
    cfg["outputs"] = []
    cfg.pop("scalar", None)
    cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
    cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                       "cv_R": 2.5}]
    eos = cfg["dynamics"]["equation-of-state"]
    cfg["dynamics"]["equation-of-state"] = {
        "type": "ideal-moist", "limiter": False,
        "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
    cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
    cfg["dynamics"]["precision"] = "float32"
    cfg["dynamics"]["perturbation"] = True
    cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5,
                                           "potential-temperature": [300.0]}
    cfg["integration"]["ncycle_out"] = 0

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    assert len(mesh.blocks) == BLOCKS, len(mesh.blocks)
    state = []
    for block in mesh.blocks:
        if device != "cpu":
            block.to(torch.device(device))
        z = block.module("coord").buffer("x1v").double().view(1, 1, -1)
        w = dict(block.named_buffers())["hydro.D"].double().clone().zero_()
        temp = 300.0 - 9.8 * z / CP
        w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
        w[kIDN] = w[kIPR] / (RD * temp)
        state.append({"hydro_w": w})
    state, _ = mesh.initialize(state)
    assert state[0]["hydro_u"].dtype == torch.float32, state[0]["hydro_u"].dtype
    for s in range(len(mesh.blocks[0].module("intg").stages)):
        mesh.forward(state, 0.1, s)
    for st in state:
        assert torch.isfinite(st["hydro_u"]).all(), "non-finite hydro_u after one step"
    print(f"CHILD OK {device}", flush=True)


def run_arm(device, timeout):
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", device],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"FAIL [{device}]: a {BLOCKS}-block FP32 perturbation Mesh.initialize + one "
              f"step did not finish in {timeout} s; Mesh.initialize most likely "
              "deadlocked on the GIL (block workers in finalize_initialization "
              "waiting for the GIL the binding thread holds in run_block_jobs)",
              flush=True)
        return False
    wall = time.perf_counter() - t0
    if p.returncode != 0 or f"CHILD OK {device}" not in p.stdout:
        print(f"FAIL [{device}]: child rc={p.returncode} after {wall:.1f} s\n"
              f"{p.stdout[-2000:]}\n{p.stderr[-4000:]}", flush=True)
        return False
    print(f"PASS [{device}]: initialize + one step in {wall:.1f} s", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default=None)
    ap.add_argument("--timeout", type=float, default=90.0)
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    sys.path.insert(0, HERE)
    from cuda_build import build_has_cuda
    devices = ["cpu"] + (["cuda"] if build_has_cuda() else [])
    ok = [run_arm(d, a.timeout) for d in devices]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
