#!/usr/bin/env python3
"""Prepare (or run inside an owner-approved allocation) the eager timing sweep.

The CUDA driver interface is defined in README.md. Preparing prints the plan
without spawning processes. This script does not allocate hardware.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import statistics

from checkpoints import manifest
from launch import RANKS, add_layout_arguments, layout_identity, native_command, result_role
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
    p.add_argument("--profile-warmup", type=int, default=3)
    p.add_argument("--max-cfl", type=float, default=3.)
    add_layout_arguments(p)
    p.add_argument("--validation-receipt", type=Path,
                   default=Path("lane-b-cuda-validation/receipt.json"))
    p.add_argument("--vertical-samples", type=int, default=30)
    p.add_argument("--vertical-builds", type=int, default=3)
    p.add_argument("--execute", action="store_true")
    return p.parse_args()


def command(a, method, value, checkpoint, name, profile=False):
    mode_arg = "--cfl" if method == "rk3s4" else "--acoustic-c"
    launch = [
        "--deck", str(a.deck), "--checkpoint", str(checkpoint),
        "--method", method, mode_arg, str(value), "--execution", "eager",
        "--output", str(a.output / name), "--seconds", str(a.seconds),
    ]
    if method == "ark3":
        launch += ["--true-rtol", "1e-8"]
    if profile:
        launch += ["--profile", "true", "--steps", str(a.profile_warmup + a.profile_steps),
                   "--warmup-steps", str(a.profile_warmup)]
    return native_command(a, launch, receipt=a.validation_receipt,
                          profile=a.output / name if profile else None)


def vertical_command(a):
    return native_command(a, [
        "--deck", str(a.deck), "--checkpoint", str(a.developed), "--execution", "eager",
        "--output", str(a.output / "vertical"), "--vertical-probe", "true",
        "--vertical-samples", str(a.vertical_samples), "--vertical-builds", str(a.vertical_builds),
    ], receipt=a.validation_receipt)


def rank_reports(case_dir, placements):
    rows = [json.loads((case_dir / f"rank-{rank}.json").read_text()) for rank in range(RANKS)]
    for rank, (row, placement) in enumerate(zip(rows, placements)):
        row["gpu_model"] = placement["gpu"]["name"]
        if (row["rank"] != rank or row["execution"] != "eager"
                or row.get("device") != f"cuda:{placement['local_rank']}"
                or row.get("result_role") != result_role(row["gpu_model"])):
            raise RuntimeError("timing row disagrees with the step 0 GPU inventory or placement")
    return rows


def vertical_measurements(case_dir, command_line, placements):
    rows = rank_reports(case_dir, placements)
    if any(r["exchange_seconds"] != 0 or r["time"] != rows[0]["time"] for r in rows):
        raise RuntimeError("unmatched vertical probe ranks, state or exchange")
    action = max(rows, key=lambda r: r["vertical_action_seconds"])
    setup = max(rows, key=lambda r: r["vertical_setup_seconds"])
    return {"action_seconds": action["vertical_action_seconds"],
            "setup_seconds": setup["vertical_setup_seconds"],
            "action_rank": action["rank"], "setup_rank": setup["rank"],
            "exchange_seconds": 0., "command": command_line, "rank_timings": rows,
            "result_role": action["result_role"]}


def profile_shares(profile):
    rhs = profile["rhs_seconds"]
    action = profile["action_seconds"]
    exchange = profile["exchange_seconds"]
    return {
        "rank": profile["slowest_rank"],
        "horizontal_action_share_of_rhs": action / rhs,
        "exposed_exchange_share_of_horizontal_action": exchange / action,
        "exposed_exchange_share_of_rhs": exchange / rhs,
    }


def vertical_inclusive_budget(control, implicit, vertical):
    horizontal_action = implicit["action_seconds"]
    action = horizontal_action + vertical["action_seconds"]
    attempts = implicit["timed_attempts"] / implicit["accepted_steps"]
    setup = attempts * vertical["setup_seconds"]
    rhs_cost = implicit["rhs_per_step"] * implicit["rhs_seconds"]
    other = implicit["other_seconds_per_step"]
    dt_control = control["simulated_seconds"] / control["accepted_steps"]
    dt_implicit = implicit["simulated_seconds"] / implicit["accepted_steps"]
    ratio = dt_implicit / dt_control
    allowed = ratio * control["step_seconds"] / 2
    projected_cost = (implicit["step_seconds"]
                      + implicit["actions_per_step"] * vertical["action_seconds"] + setup)
    return {
        "accepted_dt_ratio": ratio,
        "horizontal_only_speedup_upper_bound": ratio * control["step_seconds"] / implicit["step_seconds"],
        "vertical_inclusive_projected_speedup": ratio * control["step_seconds"] / projected_cost,
        "vertical_inclusive_projected_step_seconds": projected_cost,
        "horizontal_action_seconds_used_in_budget": horizontal_action,
        "vertical_setup_seconds_per_accepted_step": setup,
        "vertical_action_seconds": vertical["action_seconds"],
        "vertical_exchange_seconds": 0.,
        "k_break_even_r7_vertical_inclusive": ((allowed - rhs_cost - other - setup) / action - 6) / 3,
        "k_per_stage_horizontal_only_provisional": implicit["k_per_stage"],
    }


def retry_summary(row):
    proposals = row["timed_step_proposals"]
    retried = row["timed_steps_with_retry"]
    return {"result_role": row["result_role"], "slowest_rank": row["slowest_rank"],
            "stable": row["stable"], "timed_step_proposals": proposals,
            "timed_steps_with_retry": retried, "timed_retry_fraction": retried / proposals if proposals else None,
            "timed_retry_signals": row["timed_retry_signals"],
            "timed_retry_causes": row["timed_retry_causes"]}


def gate_summary(budgets, role):
    c4 = budgets.get(4.)
    projected = c4["vertical_inclusive_projected_speedup"] > 2 if c4 else None
    return {"result_role": role, "projected_vertical_inclusive_exceeds_2x_at_c4": projected,
            "deciding_gate_exceeds_2x_at_c4": projected if role != "screen-only" else None}


def summarize(case_dir, placements, command_line):
    rows = rank_reports(case_dir, placements)
    slow = max(rows, key=lambda row: row["step_seconds"])
    if any(r["rank_count"] != RANKS for r in rows):
        raise RuntimeError("wrong timing decomposition")
    if any(r["end_time"] != slow["end_time"] for r in rows):
        raise RuntimeError("ranks disagreed about the accepted time")
    for row in rows:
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
    native_stages = phases.get("control_native_stage")
    if native_stages:
        data["control_native_stage_seconds"] = native_stages["seconds"] / native_stages["count"]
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
    if a.max_cfl < 1.5 or a.seconds <= 0 or a.profile_steps <= 0 or a.profile_warmup <= 0:
        raise SystemExit("require positive run lengths and an upper CFL bracket above 1.4")
    jobs = [("rk3s4", 0.45, a.standard, "anchor", False),
            ("rk3s4", 1.4, a.standard, "first-cfl", False),
            ("ark3", 2., a.developed, "implicit-c2", False),
            ("ark3", 4., a.developed, "implicit-c4", False),
            ("rk3s4", 1.4, a.developed, "control-profile-at-example-cfl", True),
            ("ark3", 2., a.developed, "profile-c2", True),
            ("ark3", 4., a.developed, "profile-c4", True)]
    layout = layout_identity(a)
    metadata = {"machine": a.machine, "allocation": a.allocation, "placement_layout": layout,
                "fp64_gpus": RANKS, "ranks": RANKS, "pilot_wall_hours_estimate": [2, 4],
                "execution": "eager", "precision": "float64", "network": "CUDA UCX",
                "route": "separate frozen radial column",
                "estimated_validation_and_probe_minutes_within_window": [10, 20],
                "profile_warmup_steps": a.profile_warmup, "profile_timed_steps": a.profile_steps,
                "control_vic": "native rk3s4 stage weights",
                "implicit_rhs_vic": "common gamma*dt",
                "checkpoint_spinup": "estimated separately"}
    print(json.dumps(metadata), flush=True)
    if not a.execute:
        for case in jobs:
            print(shlex.join(command(a, *case)))
        print(shlex.join(vertical_command(a)))
        print("Job step 0 requires CUDA/CPU parity at 1e-13 before checkpoints and timing.")
        print("Adaptive CFL bracket: both checkpoints at each CFL, increment 0.10, refine 0.05.")
        return
    if "OWNER_TO_FILL" in {a.machine, a.allocation}:
        raise SystemExit("fill the machine and allocation after owner approval")
    for path in (a.driver, a.deck):
        if not path.is_file():
            raise SystemExit(f"missing driver or input: {path}")
    receipt = require_validation(a.validation_receipt, a)
    sha = {str(p): manifest(p, a.deck) for p in (a.standard, a.developed)}
    models = [p["gpu"]["name"] for p in receipt["placements"]]
    role = result_role(models[0])
    metadata["result_role"] = role
    metadata["action_validation"] = receipt
    metadata["gpu_models"] = models
    metadata["checkpoint_manifests"] = sha
    metadata["memory_planning_GiB_per_GPU"] = MEMORY_PLANNING_GIB
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    cache = {}

    def run(method, value, checkpoint, name, profile=False):
        case_dir = a.output / name
        cmd = command(a, method, value, checkpoint, name, profile)
        print(shlex.join(cmd), flush=True)
        if profile:
            case_dir.mkdir()
        subprocess.run(cmd, check=True)
        data = summarize(case_dir, receipt["placements"], shlex.join(cmd))
        if profile and data["stable"]:
            if data["accepted_steps"] != a.profile_steps:
                raise RuntimeError("short profiling window; inspect the run before using its shares")
            report = case_dir / f"rank-{data['slowest_rank']}.nsys-rep"
            stats = ["nsys", "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_trace",
                     "--format", "csv", str(report)]
            print(shlex.join(stats), flush=True)
            with (case_dir / "slowest-rank-kernels.csv").open("w") as stream:
                subprocess.run(stats, stdout=stream, check=True)
            data["nsys_stats_command"] = shlex.join(stats)
            (case_dir / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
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
    if (not control["stable"] or not control["accepted_steps"]
            or control["redo"] or control["interior_floor_clips"]):
        raise RuntimeError("control qualification failed; step down and inspect the logs")
    implicit = {c: run("ark3", c, a.developed, f"implicit-c{c:g}") for c in [2., 4.]}
    c4_retries = retry_summary(implicit[4.])
    (a.output / "c4-retries.json").write_text(json.dumps(c4_retries, indent=2) + "\n")
    control_profile = run("rk3s4", winner, a.developed, "control-profile", True)
    profiles = {c: run("ark3", c, a.developed, f"implicit-c{c:g}-profile", True)
                for c in implicit}
    radial_cmd = vertical_command(a)
    print(shlex.join(radial_cmd), flush=True)
    subprocess.run(radial_cmd, check=True)
    vertical = vertical_measurements(a.output / "vertical", shlex.join(radial_cmd), receipt["placements"])
    budgets = {}
    for c, data in implicit.items():
        profile = profiles[c]
        if (not data["stable"] or data["interior_floor_clips"] or not profile["stable"]
                or profile["interior_floor_clips"] or not data["accepted_steps"]
                or "exchange_seconds" not in profile):
            continue
        budgets[c] = vertical_inclusive_budget(control, data, vertical)
        budgets[c]["result_role"] = role
        budgets[c]["profile_shares"] = profile_shares(profile)
    result = {"highest_stable_cfl": winner, "control": control, "implicit": implicit,
              "control_profile": control_profile,
              "profiles": profiles, "vertical": vertical, "budgets": budgets,
              "c4_retries": c4_retries, "iteration_counts": "provisional at C=2 and C=4",
              "production_combined_speed": "unmeasured"}
    result.update(gate_summary(budgets, role))
    (a.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
