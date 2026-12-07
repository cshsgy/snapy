#!/usr/bin/env python3
"""Prepare (or run inside an owner-approved allocation) the eager timing sweep.

The CUDA driver interface is defined in README.md. Preparing prints the plan
without spawning processes. This script does not allocate hardware.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine", default="OWNER_TO_FILL")
    p.add_argument("--allocation", default="OWNER_TO_FILL")
    p.add_argument("--driver", type=Path, default=Path("OWNER_TO_FILL"))
    p.add_argument("--deck", type=Path, default=Path("examples/jupiter_gcm.yaml"))
    p.add_argument("--standard", type=Path, default=Path("OWNER_TO_FILL"))
    p.add_argument("--developed", type=Path, default=Path("OWNER_TO_FILL"))
    p.add_argument("--output", type=Path, default=Path("lane-b-timing"))
    p.add_argument("--seconds", type=float, default=86400.)
    p.add_argument("--profile-steps", type=int, default=20)
    p.add_argument("--max-cfl", type=float, default=3.)
    p.add_argument("--execute", action="store_true")
    return p.parse_args()


def command(a, method, value, checkpoint, name, profile=False):
    mode_arg = "--cfl" if method == "rk3s4" else "--acoustic-c"
    launch = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node=6", str(a.driver), "--deck", str(a.deck),
        "--checkpoint", str(checkpoint), "--method", method, mode_arg, str(value),
        "--execution", "eager", "--dtype", "float64", "--panels", "6",
        "--output", str(a.output / name), "--seconds", str(a.seconds),
        "--collect-interior-floor-clips",
    ]
    if method == "ark3":
        launch += ["--preconditioner", "fixed-compact", "--true-rtol", "1e-8"]
    if profile:
        launch += ["--cuda-events", "--nvtx", "--steps", str(a.profile_steps)]
        return ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                "-o", str(a.output / f"{name}-nsys"), *launch]
    return launch


def measured_budget(control, implicit):
    dt_control = control["simulated_seconds"] / control["accepted_steps"]
    dt_implicit = implicit["simulated_seconds"] / implicit["accepted_steps"]
    ratio = dt_implicit / dt_control
    rhs = implicit["rhs_seconds"]
    action = implicit["action_seconds"]
    exchange = implicit["exchange_seconds"]
    other = implicit["other_seconds_per_step"]
    budget = ratio * control["step_seconds"] / 2
    k_star = ((budget - 4 * rhs - other) / action - 6) / 3
    count = implicit["actions_per_step"]
    return {
        "accepted_dt_ratio": ratio,
        "action_share_of_rhs": action / rhs,
        "exposed_exchange_share_of_action": exchange / action,
        "exposed_exchange_share_of_rhs": exchange / rhs,
        "k_break_even_r7": k_star,
        "k_per_stage": implicit["k_per_stage"],
        "projected_speedup": ratio * control["step_seconds"] / (4 * rhs + count * action + other),
        "observed_speedup": ratio * control["step_seconds"] / implicit["step_seconds"],
    }


def main():
    a = arguments()
    if a.max_cfl < 1.5 or a.seconds <= 0 or a.profile_steps <= 0:
        raise SystemExit("require positive run lengths and an upper CFL bracket above 1.4")
    jobs = [("rk3s4", 0.45, a.standard, "anchor", False),
            ("rk3s4", 1.4, a.standard, "first-cfl", False),
            ("ark3", 2., a.developed, "implicit-c2", False),
            ("ark3", 4., a.developed, "implicit-c4", False),
            ("ark3", 4., a.developed, "profile-c4", True)]
    metadata = {"machine": a.machine, "allocation": a.allocation, "nodes": 1,
                "fp64_gpus": 6, "ranks": 6, "node_hours_estimate": [2, 4],
                "execution": "eager", "precision": "float64", "network": "CUDA UCX"}
    print(json.dumps(metadata), flush=True)
    if not a.execute:
        for case in jobs:
            print(shlex.join(command(a, *case)))
        print("Adaptive CFL bracket: both checkpoints at each CFL, increment 0.10, refine 0.05.")
        return
    if "OWNER_TO_FILL" in {a.machine, a.allocation}:
        raise SystemExit("fill the machine and allocation after owner approval")
    for path in (a.driver, a.deck, a.standard, a.developed):
        if not path.is_file():
            raise SystemExit(f"missing driver or input: {path}")
    import torch
    if torch.cuda.device_count() != 6:
        raise SystemExit("expose six matching CUDA devices inside the allocation")
    models = [torch.cuda.get_device_name(index) for index in range(6)]
    if len(set(models)) != 1:
        raise SystemExit(f"expected one GPU model, got {models}")
    metadata["gpu_models"] = models
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    cache = {}

    def run(method, value, checkpoint, name, profile=False):
        cmd = command(a, method, value, checkpoint, name, profile)
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, "BACKEND": "ucx"})
        data = json.loads((a.output / name / "summary.json").read_text())
        if data["execution"] != "eager" or data["rank_count"] != 6:
            raise RuntimeError("wrong execution mode or decomposition")
        return data

    def trial(cfl):
        if cfl not in cache:
            cache[cfl] = [
                run("rk3s4", cfl, checkpoint, f"cfl-{cfl:.2f}-{name}")
                for name, checkpoint in [("standard", a.standard), ("developed", a.developed)]
            ]
        return all(d["stable"] and d["redo"] == 0 and d["interior_floor_clips"] == 0
                   for d in cache[cfl])

    anchor = .45
    while not trial(anchor) and anchor > .1:
        anchor = round(anchor - .05, 2)
    if not trial(anchor):
        raise RuntimeError("no lower-CFL anchor passed")
    if trial(1.4):
        lower = 1.4
        for tick in range(15, math.floor(a.max_cfl * 10) + 1):
            upper = tick / 10
            if not trial(upper):
                break
            lower = upper
        else:
            raise RuntimeError("no failing upper bracket; extend after inspecting the pilot")
    else:
        upper = 1.4
        for tick in range(13, 0, -1):
            lower = max(anchor, tick / 10)
            if trial(lower):
                break
            upper = lower
    midpoint = round((lower + upper) / 2, 2)
    winner = midpoint if trial(midpoint) else lower
    control = run("rk3s4", winner, a.developed, "control")
    if not control["stable"] or control["redo"] or control["interior_floor_clips"]:
        raise RuntimeError("control qualification failed; step down and inspect the logs")
    implicit = {c: run("ark3", c, a.developed, f"implicit-c{c:g}") for c in [2., 4.]}
    run("rk3s4", winner, a.developed, "control-profile", True)
    for c in implicit:
        run("ark3", c, a.developed, f"implicit-c{c:g}-profile", True)
    result = {"highest_stable_cfl": winner, "control": control, "implicit": implicit,
              "budgets": {c: measured_budget(control, data) for c, data in implicit.items()}}
    result["clears_2x_at_c4"] = implicit[4.]["stable"] and result["budgets"][4.]["projected_speedup"] > 2
    (a.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
