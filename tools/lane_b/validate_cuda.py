#!/usr/bin/env python3
"""Run the CUDA and CPU action comparison before checkpoint or timing work."""
import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess

from checkpoints import sha256
from launch import RANKS, add_layout_arguments, layout_identity, native_command, result_role


ACTION_RTOL = 1e-13


def check_placement(placements, layout):
    if len(placements) != RANKS or len({row["host"] for row in placements}) != layout["nodes"]:
        raise ValueError("step 0 did not use the selected node count")
    if (len({(r["gpu"]["name"], r["gpu"]["total_memory"]) for r in placements}) != 1
            or any(row["rank"] != i or row["local_rank"] != i % layout["ranks_per_node"]
                   for i, row in enumerate(placements))):
        raise ValueError("step 0 requires six matching GPUs and the selected rank placement")


def validation_identity(args):
    return {"machine": args.machine, "allocation": args.allocation,
            "executable_sha256": sha256(args.driver), "deck_sha256": sha256(args.deck),
            "placement_layout": layout_identity(args)}


def require_validation(receipt, args):
    payload = json.loads(receipt.read_text())
    if payload["identity"] != validation_identity(args):
        raise ValueError("rerun step 0 for this build, deck, allocation and layout")
    check_placement(payload["placements"], payload["identity"]["placement_layout"])
    check_ranks(payload["ranks"], payload["placements"])
    return payload


def check_ranks(rows, placements):
    if len(rows) != RANKS or len(placements) != RANKS:
        raise ValueError("step 0 requires six CUDA action reports")
    for i, (row, placement) in enumerate(zip(rows, placements)):
        errors = [row.get(f"{direction}_relative_max", math.inf)
                  for direction in ("horizontal", "vertical")]
        if (row.get("job_step") != 0 or row["rank"] != i
                or row["device"] != f"cuda:{placement['local_rank']}"
                or row.get("result_role") != result_role(placement["gpu"]["name"])
                or row["passed"] is not True or row.get("action_relative_tolerance") != ACTION_RTOL
                or not all(0 <= error <= ACTION_RTOL for error in errors)):
            raise ValueError("step 0 requires both CUDA actions on all six ranks within 1e-13")


def write_reduced_deck(deck, path):
    import yaml

    config = yaml.safe_load(deck.read_text())
    config["geometry"]["cells"].update(nx1=8, nx2=6, nx3=6)
    bounds = config["geometry"]["bounds"]
    bounds["x1max"] = bounds["x1min"] + 10000.
    path.write_text(yaml.safe_dump(config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", default="OWNER_TO_FILL")
    parser.add_argument("--allocation", default="OWNER_TO_FILL")
    parser.add_argument("--driver", type=Path, default=Path("build/bin/lane_b_jupiter"))
    parser.add_argument("--deck", type=Path, default=Path("examples/jupiter_gcm.yaml"))
    parser.add_argument("--output", type=Path, default=Path("lane-b-cuda-validation"))
    add_layout_arguments(parser)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    deck = args.output / "validation.yaml"
    cmd = native_command(args, [
        "--deck", str(deck), "--output", str(args.output), "--execution", "eager",
        "--validate-action", "true",
    ], inventory=args.output)
    print(f"Job step 0 (FP64 CUDA vs CPU, relative tolerance {ACTION_RTOL:g}):",
          shlex.join(cmd), flush=True)
    if not args.execute:
        return
    if "OWNER_TO_FILL" in {args.machine, args.allocation}:
        parser.error("execution needs an owner-confirmed machine and allocation")
    identity = validation_identity(args)
    args.output.mkdir(parents=True, exist_ok=False)
    write_reduced_deck(args.deck, deck)
    subprocess.run(cmd, check=True)
    ranks = [json.loads((args.output / f"rank-{i}.json").read_text()) for i in range(RANKS)]
    placements = [json.loads((args.output / f"placement-{i}.json").read_text()) for i in range(RANKS)]
    check_placement(placements, identity["placement_layout"])
    check_ranks(ranks, placements)
    (args.output / "receipt.json").write_text(json.dumps(
        {"identity": identity, "command": shlex.join(cmd), "ranks": ranks,
         "placements": placements}, indent=2) + "\n")


if __name__ == "__main__":
    main()
