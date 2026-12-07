#!/usr/bin/env python3
"""Prepare one Jupiter start and one control-developed state shared by both arms."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from launch import add_layout_arguments, native_command


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def manifest(directory, deck, write=False):
    pins = {"deck_sha256": sha256(deck), "panels": {
        f"panel-{i}.pt": sha256(directory / f"panel-{i}.pt") for i in range(6)}}
    path = directory / "manifest.json"
    if write:
        with path.open("x") as output:
            json.dump(pins, output, indent=2)
    elif json.loads(path.read_text()) != pins:
        raise ValueError(f"checkpoint differs from manifest: {directory}")
    return pins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine", default="OWNER_TO_FILL")
    p.add_argument("--allocation", default="OWNER_TO_FILL")
    p.add_argument("--driver", type=Path, default=Path("build/bin/lane_b_jupiter"))
    p.add_argument("--deck", type=Path, default=Path("examples/jupiter_gcm.yaml"))
    p.add_argument("--out", type=Path, default=Path("lane-b-checkpoints"))
    p.add_argument("--spinup-seconds", type=float, default=86400.)
    add_layout_arguments(p)
    p.add_argument("--validation-receipt", type=Path,
                   default=Path("lane-b-cuda-validation/receipt.json"))
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if a.spinup_seconds <= 0:
        p.error("spinup duration must be positive")
    standard, developed = a.out / "standard", a.out / "developed"
    common = ["--deck", str(a.deck), "--method", "rk3s4", "--execution", "eager",
              "--cfl", "0.45", "--warmup-steps", "0"]
    cases = [
        common + ["--initialize-only", "true", "--output", str(a.out / "initial-log"),
                  "--write-checkpoint", str(standard)],
        common + ["--checkpoint", str(standard), "--seconds", str(a.spinup_seconds),
                  "--output", str(a.out / "spinup-log"), "--write-checkpoint", str(developed)],
    ]
    commands = [native_command(a, case, receipt=a.validation_receipt) for case in cases]
    for cmd in commands:
        print(shlex.join(cmd), flush=True)
    if not a.execute:
        return
    if "OWNER_TO_FILL" in {a.machine, a.allocation}:
        p.error("execution needs an owner-confirmed machine and allocation")
    from validate_cuda import require_validation

    require_validation(a.validation_receipt, a)
    for cmd, directory in zip(commands, (standard, developed)):
        subprocess.run(cmd, check=True)
        manifest(directory, a.deck, write=True)


if __name__ == "__main__":
    main()
