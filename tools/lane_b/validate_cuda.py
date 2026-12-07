#!/usr/bin/env python3
"""Run the CUDA and CPU action comparison before checkpoint or timing work."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess

from checkpoints import native_command, sha256


HORIZONTAL_RTOL = 1e-13


def gpu_inventory():
    import torch

    if torch.cuda.device_count() != 6:
        raise ValueError("expose six matching CUDA GPUs inside the approved allocation")
    devices = [torch.cuda.get_device_properties(i) for i in range(6)]
    if len({(d.name, d.total_memory) for d in devices}) != 1:
        raise ValueError("validation needs six matching GPU models and memory sizes")
    return [{"name": d.name, "total_memory": d.total_memory,
             "uuid": str(getattr(d, "uuid", ""))} for d in devices]


def validation_identity(machine, allocation, driver, deck):
    return {"machine": machine, "allocation": allocation,
            "executable_sha256": sha256(driver), "deck_sha256": sha256(deck),
            "devices": gpu_inventory()}


def require_validation(receipt, machine, allocation, driver, deck):
    payload = json.loads(receipt.read_text())
    if payload["identity"] != validation_identity(machine, allocation, driver, deck):
        raise ValueError("rerun CUDA validation for this build, deck and allocation")
    check_ranks(payload["ranks"])
    return payload


def check_ranks(rows):
    if len(rows) != 6 or any(
        r.get("job_step") != 0 or r["rank"] != i or r["device"] != f"cuda:{i}"
        or r["passed"] is not True or r.get("horizontal_relative_tolerance") != HORIZONTAL_RTOL
        or not math.isfinite(r["horizontal_relative_max"])
        or not 0 <= r["horizontal_relative_max"] <= HORIZONTAL_RTOL
        for i, r in enumerate(rows)
    ):
        raise ValueError("step 0 requires all six CUDA actions to match CPU within 1e-13")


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
    parser.add_argument("--port", type=int, default=29517)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    deck = args.output / "validation.yaml"
    cmd = native_command(args.driver, args.port) + [
        "--deck", str(deck), "--output", str(args.output), "--execution", "eager",
        "--validate-action", "true",
    ]
    print(f"Job step 0 (FP64 CUDA vs CPU, relative tolerance {HORIZONTAL_RTOL:g}):",
          shlex.join(cmd), flush=True)
    if not args.execute:
        return
    if "OWNER_TO_FILL" in {args.machine, args.allocation}:
        parser.error("execution needs an owner-confirmed machine and allocation")
    identity = validation_identity(args.machine, args.allocation, args.driver, args.deck)
    args.output.mkdir(parents=True, exist_ok=False)
    write_reduced_deck(args.deck, deck)
    subprocess.run(cmd, check=True, env={**os.environ, "BACKEND": "ucx"})
    ranks = [json.loads((args.output / f"rank-{i}.json").read_text()) for i in range(6)]
    check_ranks(ranks)
    (args.output / "receipt.json").write_text(json.dumps(
        {"identity": identity, "command": shlex.join(cmd), "ranks": ranks}, indent=2) + "\n")


if __name__ == "__main__":
    main()
