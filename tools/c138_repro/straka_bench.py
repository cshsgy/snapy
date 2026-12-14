#!/usr/bin/env python3
"""Lane-2 gate 3: the stock Straka deck (ideal-gas, LMARS, WENO5, RK3, tracer on) under
cuda-graph strict on one GPU, cell updates per second on a sweep of grids. Arms:
fp64 (the stock deck, dynamics.perturbation off) and fp32pert (dynamics.perturbation
true, precision float32). With both arms the repeats alternate fp64, fp32pert,
fp64, ... (three pairs by default) on the same GPU; the per-arm median and the
ratio fp64/fp32pert of the median ms/step are reported per grid (gate: >= 1.5 at
1024x4096).

  python straka_bench.py --out bench.json [--arms fp64,fp32pert] [--grids ...] [--warm 20] [--steps 100]
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import yaml
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR

RD = 8.31446261815324 / 29.0e-3   # ideal-gas, weight 29e-3
CP = 3.5 * RD                     # gammad 1.4


ARMS = {"fp64": ({}, torch.float64),
        "fp64moist": ({"perturbation": False}, torch.float64),
        "fp32pert": ({"perturbation": True, "precision": "float32"}, torch.float32),
        "pert64": ({"perturbation": True, "precision": "float64"}, torch.float64)}


def moist_dry_deck(cfg):
    """lane 1 (perturbation-core a1e692e0) admits the key with ideal-moist only: the dry
    Straka gas as a one-species moist deck (composition ~29e-3 kg/mol, cv_R 2.5 = gamma
    1.4) with the isentropic background as the reference column"""
    cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
    cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                       "cv_R": 2.5}]
    eos = cfg["dynamics"]["equation-of-state"]
    cfg["dynamics"]["equation-of-state"] = {
        "type": "ideal-moist", "limiter": eos.get("limiter", False),
        "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
    cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5, "potential-temperature": [300.0]}
    # precision float32 is admitted with hllc only (hydro.cpp: anomaly + hllc); the
    # fp64moist arm takes it too so the moist pair differs by the key alone
    cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}


def make_block(nx1, nx2, device, arm):
    root = Path(os.environ["SNAPY_EXAMPLES"])
    cfg = yaml.safe_load((root / "straka.yaml").read_text())
    cfg["geometry"]["cells"].update(nx1=nx1, nx2=nx2)
    cfg["distribute"]["nb2"] = 1
    cfg["outputs"] = []
    dyn, want = ARMS[arm]
    if dyn:
        moist_dry_deck(cfg)
        cfg["dynamics"].update(dyn)
    cfg["integration"].update({"ncycle_out": 0, "execution": "cuda-graph",
                               "execution-strict": True, "nlim": -1, "tlim": 1.0e9})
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
    # the state's dtype is recorded, not asserted: lane 1 before its stage path keeps
    # the FP64 conserved state under the key (FP32 reconstruction and fluxes only)
    if state["hydro_u"].dtype != want:
        print(f"note: arm {arm} state is {state['hydro_u'].dtype}, wanted {want}", flush=True)
    return block, state


def run(nx1, nx2, device, warm, steps, dt, arm):
    block, state = make_block(nx1, nx2, device, arm)
    nstage = len(block.intg.stages)

    def advance():
        for s in range(nstage):
            block.forward(state, dt, s)

    allowed = block.max_time_step(state)
    assert dt <= allowed * (1 + 1e-10), (nx1, nx2, dt, allowed)
    for _ in range(warm):
        advance()
        assert block.check_redo(state) == 0
    torch.cuda.synchronize()
    rep0 = dict(block.execution_report())
    t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    wall0 = time.perf_counter()
    t0.record()
    for _ in range(steps):
        advance()
    t1.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - wall0
    assert block.check_redo(state) == 0
    assert torch.isfinite(state["hydro_u"]).all()
    rep1 = dict(block.execution_report())
    ms = t0.elapsed_time(t1)
    cells = nx1 * nx2
    return {"arm": arm, "nx1": nx1, "nx2": nx2, "cells": cells, "dt": dt, "steps": steps,
            "gpu_ms_per_step": ms / steps, "wall_s": wall,
            "cell_updates_per_s": cells * steps / (ms / 1000.0),
            "replays_in_window": rep1["replays"] - rep0["replays"],
            "captures_total": rep1["captures"], "eager_total": rep1["eager"],
            "cuts_total": rep1.get("cuts", 0), "peak_alloc_MiB": torch.cuda.max_memory_allocated() / 2**20}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grids", default="64x256,128x512,256x1024,512x2048,1024x4096")
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3, help="repeats per arm, alternating")
    ap.add_argument("--arms", default="fp64")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ["DEVICE"] = "cuda"; os.environ["DEVICE_ID"] = "0"
    torch.set_num_threads(1)
    dev = torch.device("cuda")
    results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "deck": "examples/straka.yaml (ideal-gas, lmars, weno5, rk3, tracer on), cuda-graph strict",
               "arms": a.arms.split(","), "warm": a.warm, "steps": a.steps, "repeats": a.repeats,
               "grids": []}
    for g in a.grids.split(","):
        nx1, nx2 = (int(v) for v in g.split("x"))
        dt = 0.1 * 64.0 / nx1   # the stock 0.1 s at 64x256, scaled with the cell size
        runs = {arm: [] for arm in results["arms"]}
        for r in range(a.repeats):
            for arm in results["arms"]:  # alternate the arms within each pair
                torch.cuda.reset_peak_memory_stats()
                res = run(nx1, nx2, dev, a.warm, a.steps, dt, arm)
                runs[arm].append(res)
                print(f"{g} {arm} repeat {r}: {res['gpu_ms_per_step']:.3f} ms/step, "
                      f"{res['cell_updates_per_s']:.4g} cell-updates/s, replays {res['replays_in_window']}, "
                      f"eager {res['eager_total']}, peak {res['peak_alloc_MiB']:.0f} MiB", flush=True)
                torch.cuda.empty_cache()
        entry = {"grid": g, "runs": runs, "median": {}}
        for arm, rs in runs.items():
            entry["median"][arm] = sorted(rs, key=lambda x: x["gpu_ms_per_step"])[len(rs) // 2]
        if "fp64" in runs and "fp32pert" in runs:
            entry["ratio_fp64_over_fp32pert"] = (entry["median"]["fp64"]["gpu_ms_per_step"]
                                                 / entry["median"]["fp32pert"]["gpu_ms_per_step"])
            print(f"{g} ratio fp64/fp32pert (median ms/step): {entry['ratio_fp64_over_fp32pert']:.3f}", flush=True)
        results["grids"].append(entry)
        a.out.write_text(json.dumps(results, indent=1))
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
