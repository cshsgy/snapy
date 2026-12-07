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
import statistics

from checkpoints import manifest, native_command
from validate_cuda import require_validation


MEMORY_PLANNING_GIB = {
    "mesh_cpu_RSS_estimate": 1.96,
    "assembly_residual_cpu_RSS_estimate": 1.21,
    "GMRES_basis_estimate_range": [.75, 1.0],
    "cached_coefficients_cpu_measured": .668206,
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine", default="OWNER_TO_FILL")
    p.add_argument("--allocation", default="OWNER_TO_FILL")
    p.add_argument("--driver", type=Path, default=Path("build/bin/lane_b_jupiter"))
    p.add_argument("--deck", type=Path, default=Path("examples/jupiter_gcm.yaml"))
    p.add_argument("--standard", type=Path, default=Path("OWNER_TO_FILL"))
    p.add_argument("--developed", type=Path, default=Path("OWNER_TO_FILL"))
    p.add_argument("--output", type=Path, default=Path("lane-b-timing"))
    p.add_argument("--seconds", type=float, default=86400.)
    p.add_argument("--profile-steps", type=int, default=20)
    p.add_argument("--max-cfl", type=float, default=3.)
    p.add_argument("--port", type=int, default=29517)
    p.add_argument("--validation-receipt", type=Path,
                   default=Path("lane-b-cuda-validation/receipt.json"))
    p.add_argument("--vertical-samples", type=int, default=30)
    p.add_argument("--vertical-builds", type=int, default=3)
    p.add_argument("--execute", action="store_true")
    return p.parse_args()


def command(a, method, value, checkpoint, name, profile=False):
    mode_arg = "--cfl" if method == "rk3s4" else "--acoustic-c"
    launch = native_command(a.driver, a.port) + [
        "--deck", str(a.deck), "--checkpoint", str(checkpoint),
        "--method", method, mode_arg, str(value), "--execution", "eager",
        "--output", str(a.output / name), "--seconds", str(a.seconds),
    ]
    if method == "ark3":
        launch += ["--true-rtol", "1e-8"]
    if profile:
        launch += ["--profile", "true", "--steps", str(a.profile_steps), "--warmup-steps", "0"]
        return ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                "-o", str(a.output / f"{name}-nsys"), *launch]
    return launch


def vertical_command(a):
    return native_command(a.driver, a.port) + [
        "--deck", str(a.deck), "--checkpoint", str(a.developed), "--execution", "eager",
        "--output", str(a.output / "vertical"), "--vertical-probe", "true",
        "--vertical-samples", str(a.vertical_samples), "--vertical-builds", str(a.vertical_builds),
    ]


def vertical_measurements(case_dir, command_line, models):
    rows = [json.loads((case_dir / f"rank-{rank}.json").read_text()) for rank in range(6)]
    if any(r["rank"] != i or r["execution"] != "eager" or r["exchange_seconds"] != 0
           or r["time"] != rows[0]["time"] for i, r in enumerate(rows)):
        raise RuntimeError("unmatched vertical probe ranks, state or exchange")
    for i, r in enumerate(rows):
        r["gpu_model"] = models[i]
    action = max(rows, key=lambda r: r["vertical_action_seconds"])
    setup = max(rows, key=lambda r: r["vertical_setup_seconds"])
    return {"action_seconds": action["vertical_action_seconds"],
            "setup_seconds": setup["vertical_setup_seconds"],
            "action_rank": action["rank"], "setup_rank": setup["rank"],
            "exchange_seconds": 0., "command": command_line, "rank_timings": rows}


def measured_budget(control, implicit):
    dt_control = control["simulated_seconds"] / control["accepted_steps"]
    dt_implicit = implicit["simulated_seconds"] / implicit["accepted_steps"]
    ratio = dt_implicit / dt_control
    rhs = implicit["rhs_seconds"]
    action = implicit["action_seconds"]
    exchange = implicit["exchange_seconds"]
    other = implicit["other_seconds_per_step"]
    budget = ratio * control["step_seconds"] / 2
    rhs_per_step = implicit.get("rhs_per_step", 4)
    k_star = ((budget - rhs_per_step * rhs - other) / action - 6) / 3
    count = implicit["actions_per_step"]
    return {
        "accepted_dt_ratio": ratio,
        "action_share_of_rhs": action / rhs,
        "exposed_exchange_share_of_action": exchange / action,
        "exposed_exchange_share_of_rhs": exchange / rhs,
        "k_break_even_r7": k_star,
        "k_per_stage": implicit["k_per_stage"],
        "projected_speedup": ratio * control["step_seconds"] / (rhs_per_step * rhs + count * action + other),
        "observed_speedup": ratio * control["step_seconds"] / implicit["step_seconds"],
    }


def vertical_inclusive_budget(control, implicit, vertical):
    horizontal = measured_budget(control, implicit)
    rhs = implicit["rhs_seconds"]
    horizontal_action = implicit["action_seconds"]
    action = horizontal_action + vertical["action_seconds"]
    attempts = implicit["timed_attempts"] / implicit["accepted_steps"]
    setup = attempts * vertical["setup_seconds"]
    rhs_cost = implicit["rhs_per_step"] * rhs
    other = implicit["other_seconds_per_step"]
    ratio = horizontal["accepted_dt_ratio"]
    allowed = ratio * control["step_seconds"] / 2
    projected_cost = rhs_cost + implicit["actions_per_step"] * action + other + setup
    return {
        "accepted_dt_ratio": ratio,
        "horizontal_only_speedup_upper_bound": horizontal["observed_speedup"],
        "vertical_inclusive_projected_speedup": ratio * control["step_seconds"] / projected_cost,
        "vertical_inclusive_projected_step_seconds": projected_cost,
        "combined_action_share_of_one_rhs": action / rhs,
        "horizontal_action_share_of_one_rhs": horizontal_action / rhs,
        "vertical_action_share_of_one_rhs": vertical["action_seconds"] / rhs,
        "horizontal_exchange_share_of_combined_action": implicit["exchange_seconds"] / action,
        "horizontal_exchange_share_of_one_rhs": implicit["exchange_seconds"] / rhs,
        "vertical_setup_seconds_per_accepted_step": setup,
        "vertical_action_seconds": vertical["action_seconds"],
        "vertical_exchange_seconds": 0.,
        "k_break_even_r7_vertical_inclusive": ((allowed - rhs_cost - other - setup) / action - 6) / 3,
        "k_per_stage_horizontal_only_provisional": implicit["k_per_stage"],
    }


def summarize(case_dir, models, command_line):
    rows = [json.loads((case_dir / f"rank-{rank}.json").read_text()) for rank in range(6)]
    slow = max(rows, key=lambda row: row["step_seconds"])
    if any(r["rank_count"] != 6 or r["execution"] != "eager" for r in rows):
        raise RuntimeError("wrong execution mode or decomposition")
    if any(r["end_time"] != slow["end_time"] for r in rows):
        raise RuntimeError("ranks disagreed about the accepted time")
    for rank, row in enumerate(rows):
        row["gpu_model"] = models[rank]
        row["memory_GiB"] = {
            key.removesuffix("_bytes"): value / 2**30
            for key, value in row.items() if key.endswith("_bytes")
        }
        memory = row["memory_GiB"]
        mesh_estimate = MEMORY_PLANNING_GIB["mesh_cpu_RSS_estimate"]
        basis_upper = MEMORY_PLANNING_GIB["GMRES_basis_estimate_range"][1]
        total_upper = (mesh_estimate + basis_upper
                       + MEMORY_PLANNING_GIB["assembly_residual_cpu_RSS_estimate"]
                       + MEMORY_PLANNING_GIB["cached_coefficients_cpu_measured"])
        row["memory_vs_planning_GiB"] = {
            "mesh_delta_from_cpu_RSS": memory["mesh_allocated"] - mesh_estimate,
            "basis_capacity_delta_from_upper": memory["basis_capacity"] - basis_upper,
            "peak_allocated_delta_from_combined_upper": memory["peak_allocated"] - total_upper,
            "peak_reserved_delta_from_combined_upper": memory["peak_reserved"] - total_upper,
        }
    phases = slow["phases"]
    actions, rhs = phases.get("action", {}), phases.get("rhs", {})
    data = {**slow, "rank_timings": rows, "command": command_line,
            "slowest_rank": slow["rank"], "execution": "eager",
            "stable": all(r["stable"] for r in rows)}
    if actions and rhs and slow["accepted_steps"]:
        n = slow["accepted_steps"]
        data.update(
            rhs_seconds=rhs["seconds"] / rhs["count"],
            rhs_per_step=rhs["count"] / n,
            action_seconds=actions["seconds"] / actions["count"],
            actions_per_step=actions["count"] / n,
            other_seconds_per_step=(slow["step_seconds"] - (rhs["seconds"] + actions["seconds"])/n),
            k_per_stage=[statistics.fmean(k) for k in slow["stages_k"]],
            k_per_step=[sum(k) for k in zip(*slow["stages_k"])],
        )
        groups = [s["seconds"] for name, s in phases.items() if name.startswith("exchange_")]
        if groups:
            data["exchange_seconds"] = sum(groups) / actions["count"]
    (case_dir / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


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
                "execution": "eager", "precision": "float64", "network": "CUDA UCX",
                "route": "separate frozen radial column",
                "estimated_validation_and_probe_minutes_within_window": [10, 20],
                "control_vic": "native rk3s4 stage weights",
                "implicit_rhs_vic": "common gamma*dt",
                "checkpoint_spinup": "estimated separately"}
    print(json.dumps(metadata), flush=True)
    if not a.execute:
        for case in jobs:
            print(shlex.join(command(a, *case)))
        print(shlex.join(vertical_command(a)))
        print("Require CUDA validation before checkpoints and timing.")
        print("Adaptive CFL bracket: both checkpoints at each CFL, increment 0.10, refine 0.05.")
        return
    if "OWNER_TO_FILL" in {a.machine, a.allocation}:
        raise SystemExit("fill the machine and allocation after owner approval")
    for path in (a.driver, a.deck):
        if not path.is_file():
            raise SystemExit(f"missing driver or input: {path}")
    receipt = require_validation(a.validation_receipt, a.machine, a.allocation, a.driver, a.deck)
    sha = {str(p): manifest(p, a.deck) for p in (a.standard, a.developed)}
    models = [d["name"] for d in receipt["identity"]["devices"]]
    metadata["action_validation"] = receipt
    metadata["gpu_models"] = models
    metadata["checkpoint_manifests"] = sha
    metadata["memory_planning_GiB_per_GPU"] = MEMORY_PLANNING_GIB
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    cache = {}

    def run(method, value, checkpoint, name, profile=False):
        cmd = command(a, method, value, checkpoint, name, profile)
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, "BACKEND": "ucx"})
        if profile:
            report = a.output / f"{name}-nsys.nsys-rep"
            stats = ["nsys", "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_trace",
                     "--format", "csv", str(report)]
            print(shlex.join(stats), flush=True)
            with (a.output / f"{name}-kernels.csv").open("w") as stream:
                subprocess.run(stats, stdout=stream, check=True)
        return summarize(a.output / name, models, shlex.join(cmd))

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
    if (not control["stable"] or not control["accepted_steps"]
            or control["redo"] or control["interior_floor_clips"]):
        raise RuntimeError("control qualification failed; step down and inspect the logs")
    implicit = {c: run("ark3", c, a.developed, f"implicit-c{c:g}") for c in [2., 4.]}
    run("rk3s4", winner, a.developed, "control-profile", True)
    profiles = {c: run("ark3", c, a.developed, f"implicit-c{c:g}-profile", True)
                for c in implicit}
    radial_cmd = vertical_command(a)
    print(shlex.join(radial_cmd), flush=True)
    subprocess.run(radial_cmd, check=True, env={**os.environ, "BACKEND": "ucx"})
    vertical = vertical_measurements(a.output / "vertical", shlex.join(radial_cmd), models)
    budgets = {}
    for c, data in implicit.items():
        profile = profiles[c]
        if (not data["stable"] or data["interior_floor_clips"] or not profile["stable"]
                or "exchange_seconds" not in profile):
            continue
        # Exposed exchange comes from the synchronized instrumented companion.
        budgets[c] = vertical_inclusive_budget(
            control, {**data, "exchange_seconds": profile["exchange_seconds"]}, vertical)
        budgets[c].update(
            exchange_profile_rank=profile["slowest_rank"],
            exposed_exchange_share_of_profile_action=profile["exchange_seconds"] / profile["action_seconds"],
        )
    result = {"highest_stable_cfl": winner, "control": control, "implicit": implicit,
              "profiles": profiles, "vertical": vertical, "budgets": budgets,
              "iteration_counts": "provisional at C=2 and C=4",
              "production_combined_speed": "unmeasured"}
    result["projected_vertical_inclusive_exceeds_2x_at_c4"] = (
        4. in budgets and budgets[4.]["vertical_inclusive_projected_speedup"] > 2)
    (a.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
