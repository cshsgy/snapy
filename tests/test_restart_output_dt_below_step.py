#!/usr/bin/env python3
"""A resumed run writes one record per output time when the output dt is below
the model step (#430).

With an output dt shorter than the model step the schedule fires on every pass
and next_time lags behind the model time. The restart saved next_time advanced
by one dt only, which stayed at or below the resume time, so the resumed run
wrote the resume-time record again under the next file number. The restart now
saves the first schedule point strictly above the dump time.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKIP_CODE = 125

try:
  import netCDF4
  import numpy as np
  import torch
  import yaml
except Exception as exc:  # pragma: no cover - dependency guard
  print(f"Skipping test_restart_output_dt_below_step: import failed: {exc}")
  sys.exit(SKIP_CODE)

RESTART_DT = 1.6   # above the model step (about 1.04 s at this resolution)
FRAME_DT = 0.5     # below the model step: the netcdf schedule fires every pass
BASE_TLIM = 3.0
RESUME_TLIM = 4.0


def write_case(base_yaml: Path, case_dir: Path, tlim: float) -> Path:
  if case_dir.exists():
    shutil.rmtree(case_dir)
  case_dir.mkdir(parents=True)
  config = yaml.safe_load(base_yaml.read_text())
  config["geometry"]["cells"].update({"nx1": 16, "nx2": 64, "nx3": 1})
  dist = config.setdefault("distribute", {})
  dist.update({"layout": "slab", "backend": "gloo", "nb2": 1, "nb3": 1,
               "blocks_per_process": 1})
  integration = config.setdefault("integration", {})
  integration.update({"tlim": tlim, "nlim": -1, "ncycle_out": 0})
  config["output_dir"] = "."
  config["outputs"] = [{"type": "restart", "dt": RESTART_DT},
                       {"type": "netcdf", "variables": ["prim"], "dt": FRAME_DT}]
  target = case_dir / base_yaml.name
  target.write_text(yaml.safe_dump(config, sort_keys=False))
  return target


def frames(case_dir: Path) -> list[tuple[int, float]]:
  """(file number, time) of each netcdf frame, by file number."""
  out = []
  for f in case_dir.iterdir():
    m = re.search(r"\.out\d+\.(\d{5})\.nc$", f.name)
    if not m:
      continue
    with netCDF4.Dataset(f, "r") as d:
      out.append((int(m.group(1)),
                  float(np.asarray(d.variables["time"][:]).ravel()[0])))
  return sorted(out)


def restart_last_time(path: Path) -> float:
  """last_time from block 0 of a restart bundle or plain checkpoint."""
  with path.open("rb") as f:
    if f.readline().strip() == b"SNAPY_RESTART_BUNDLE_V1":
      n = int(f.readline())
      sizes = [int(f.readline().rstrip(b"\n").split(b"\t")[1]) for _ in range(n)]
      if f.readline() != b"\n":
        raise ValueError(f"{path}: bundle header missing terminator")
      payload = f.read(sizes[0])
    else:
      f.seek(0)
      payload = f.read()
  with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
    tmp.write(payload)
  try:
    module = torch.jit.load(tmp.name, map_location="cpu")
  finally:
    os.unlink(tmp.name)
  tensors = dict(module.named_parameters())
  tensors.update(module.named_buffers(remove_duplicate=False))
  return float(tensors["last_time"].item())


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--build-dir", required=True)
  parser.add_argument("--build-type", required=True)
  args = parser.parse_args()

  build_dir = Path(args.build_dir).resolve()
  repo_root = Path(__file__).resolve().parent.parent
  exe = build_dir / "bin" / f"straka.{args.build_type}"
  if not exe.exists():
    raise FileNotFoundError(f"missing executable {exe}")
  torchrun = shutil.which("torchrun")
  if torchrun is None:
    raise FileNotFoundError("torchrun not found in PATH")
  env = os.environ.copy()
  env["BACKEND"] = "gloo"
  launch = [torchrun, "--standalone", "--local-addr=127.0.0.1", "--no-python",
            "--nproc-per-node=1", str(exe)]

  base_dir = build_dir / "tests" / "restart_dt_below_step_base"
  base_yaml = write_case(repo_root / "examples" / "straka.yaml", base_dir, BASE_TLIM)
  subprocess.run(launch + [str(base_yaml)], cwd=base_dir, env=env, check=True)
  base = frames(base_dir)
  source = next(base_dir.glob("*.00001.restart"))
  t0 = restart_last_time(source)
  # the netcdf dt must be below the step for this test to mean anything
  steps = [b - a for (_, a), (_, b) in zip(base, base[1:])]
  if not steps or min(steps) <= FRAME_DT:
    raise AssertionError(f"base frames {base}: the model step is not above {FRAME_DT}")
  if [n for n, _ in base] != list(range(len(base))):
    raise AssertionError(f"base run wrote frames {base}, expected numbers 0..n")
  before = [(n, t) for n, t in base if t <= t0]

  resumed_dir = build_dir / "tests" / "restart_dt_below_step_resumed"
  resumed_yaml = write_case(repo_root / "examples" / "straka.yaml", resumed_dir,
                            RESUME_TLIM)
  subprocess.run(launch + [str(resumed_yaml), "--restart", str(source)],
                 cwd=resumed_dir, env=env, check=True)
  resumed = frames(resumed_dir)
  if not resumed:
    raise AssertionError("the resumed run wrote no netcdf frame")

  combined = before + resumed
  numbers = [n for n, _ in combined]
  times = [t for _, t in combined]
  if numbers != list(range(len(combined))):
    raise AssertionError(
        f"file numbers are not contiguous across the restart: base {before}, "
        f"resumed {resumed}")
  if any(b <= a for a, b in zip(times, times[1:])):
    raise AssertionError(
        f"a record time is written twice across the restart at t0={t0}: "
        f"base {before}, resumed {resumed}")
  if resumed[0][1] <= t0:
    raise AssertionError(
        f"the resumed run wrote its first frame at or before t0={t0}: {resumed}")
  print(f"ok: base {base}, resumed from t0={t0} wrote {resumed}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
