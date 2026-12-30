#!/usr/bin/env python3
"""A run stopped by a signal leaves a final restart whose label matches its
state, and a resume from it continues the uninterrupted run exactly (#510).

Before the fix, Mesh::check_redo returned -1 as soon as a signal was pending,
so the driver left the loop with the next step's state under the previous
step's cycle and time. Here one process runs the Straka example on a small
grid and is stopped by SIGTERM, SIGINT and SIGALRM (SNAPy sets no wall-clock
timer itself; a wall-clock limit arrives as SIGALRM from outside). For each
stop, a reference run with ``nlim`` equal to the final restart's cycle must
hold the same time and the same conserved, primitive and scalar state. A
resume from the SIGTERM stop must then equal the reference at a later cycle.
Last, a signal sent during the step that reaches an output time must leave
that output written exactly once over the stopped and the resumed run.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SKIP_CODE = 125

try:
  import torch
  import yaml
except Exception as exc:  # pragma: no cover - dependency guard
  print(f"Skipping test_restart_signal_stop: import failed: {exc}")
  sys.exit(SKIP_CODE)

STATE_KEYS = ("hydro_u", "hydro_w", "scalar_s")


def make_case_yaml(target: Path, outputs: list, tlim: float = 1.0e5,
                   nlim: int = -1, cells: tuple = (16, 64)) -> None:
  source = Path(__file__).resolve().parent.parent / "examples" / "straka.yaml"
  with source.open("r") as f:
    config = yaml.safe_load(f)
  config["geometry"]["cells"].update(nx1=cells[0], nx2=cells[1])
  config["distribute"]["nb2"] = 1
  integration = config["integration"]
  integration["tlim"] = tlim
  integration["nlim"] = nlim
  integration["ncycle_out"] = 1
  config["outputs"] = outputs
  with target.open("w") as f:
    yaml.safe_dump(config, f, sort_keys=False)


def load_restart(path: Path) -> dict:
  m = torch.jit.load(str(path), map_location="cpu")
  return dict(list(m.named_parameters()) + list(m.named_buffers()))


def cycle_fields(line: str) -> dict:
  fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
  return {"cycle": int(fields["cycle"]), "time": float(fields["time"]),
          "dt": float(fields["dt"])}


def run_plain(exe: Path, cwd: Path, deck: str, restart: Path = None) -> str:
  cmd = [str(exe), deck]
  if restart is not None:
    cmd += ["--restart", str(restart)]
  print(f"+ (cd {cwd} && {' '.join(cmd)})")
  log = cwd / "run.log"
  with log.open("w") as out:
    subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                   check=True)
  return log.read_text()


def run_until_signal(exe: Path, cwd: Path, deck: str, sig: int,
                     trigger) -> str:
  """Start a run and send ``sig`` as soon as a cycle line satisfies
  ``trigger``. The cycle line is printed before the step is computed, so the
  signal arrives during that step."""
  # The driver's stdout is fully buffered on a pipe, so without line
  # buffering the cycle lines arrive thousands of bytes late.
  stdbuf = shutil.which("stdbuf")
  cmd = ([stdbuf, "-oL"] if stdbuf else []) + [str(exe), deck]
  print(f"+ (cd {cwd} && {' '.join(cmd)})  [stop with signal {sig}]")
  log_lines = []
  proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1)
  sent = False
  deadline = time.monotonic() + 300.
  for line in proc.stdout:
    log_lines.append(line)
    if not sent and line.startswith("cycle=") and trigger(cycle_fields(line)):
      proc.send_signal(sig)
      sent = True
    if time.monotonic() > deadline:
      proc.kill()
      raise TimeoutError("the stopped run did not end in time")
  proc.wait()
  text = "".join(log_lines)
  (cwd / "run.log").write_text(text)
  if not sent:
    raise AssertionError("the run ended before the signal could be sent")
  if proc.returncode != 0:
    raise subprocess.CalledProcessError(proc.returncode, cmd)
  return text


def assert_equal_state(a: dict, b: dict, label: str) -> None:
  if float(a["last_time"]) != float(b["last_time"]):
    raise AssertionError(f"{label}: last_time {float(a['last_time']):.17g} "
                         f"!= {float(b['last_time']):.17g}")
  if int(a["last_cycle"]) != int(b["last_cycle"]):
    raise AssertionError(f"{label}: last_cycle {int(a['last_cycle'])} != "
                         f"{int(b['last_cycle'])}")
  for key in STATE_KEYS:
    if key not in a and key not in b:
      continue
    if (key in a) != (key in b):
      raise AssertionError(f"{label}: {key} present in only one file")
    if not torch.equal(a[key], b[key]):
      diff = (a[key].double() - b[key].double()).abs().max().item()
      raise AssertionError(f"{label}: {key} differs, max |difference| {diff}")


def fresh(path: Path) -> Path:
  if path.exists():
    shutil.rmtree(path)
  path.mkdir(parents=True)
  return path


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--build-dir", required=True)
  parser.add_argument("--build-type", required=True)
  args = parser.parse_args()

  build_dir = Path(args.build_dir).resolve()
  exe = build_dir / "bin" / f"straka.{args.build_type}"
  if not exe.exists():
    raise FileNotFoundError(f"missing executable {exe}")
  if os.name != "posix":
    print("Skipping test_restart_signal_stop: POSIX signals needed")
    return SKIP_CODE

  tests_dir = build_dir / "tests"
  root = fresh(tests_dir / "restart_signal_stop")
  final_only = [{"type": "restart", "dt": 1.0e9}]

  # 1. The final restart of a signal-stopped run equals the reference run
  #    with the same cycle count, for each handled signal.
  stopped = {}
  for name, sig in (("term", signal.SIGTERM), ("int", signal.SIGINT),
                    ("alrm", signal.SIGALRM)):
    case = fresh(root / f"stop_{name}")
    make_case_yaml(case / "straka.yaml", final_only)
    text = run_until_signal(exe, case, "straka.yaml", sig,
                            lambda f: f["cycle"] >= 12)
    final = case / "straka.final.restart"
    if not final.exists():
      raise FileNotFoundError(f"missing final restart {final}")
    state = load_restart(final)
    n = int(state["last_cycle"])
    if n < 12:
      raise AssertionError(f"{name}: stopped at cycle {n}, before the signal")
    if "Terminating on" not in text or "abnormally" in text:
      raise AssertionError(f"{name}: no clean termination message")
    ref = fresh(root / f"ref_{name}")
    make_case_yaml(ref / "straka.yaml", final_only, nlim=n)
    run_plain(exe, ref, "straka.yaml")
    assert_equal_state(state, load_restart(ref / "straka.final.restart"),
                       f"{name} stop at cycle {n}")
    stopped[name] = (case, n)
    print(f"{name}: final restart at cycle {n} equals the reference")

  # 2. A resume from the SIGTERM stop equals the uninterrupted run later on.
  case, n = stopped["term"]
  later = n + 30
  resumed = fresh(root / "resumed")
  make_case_yaml(resumed / "straka.yaml", final_only, nlim=later)
  run_plain(exe, resumed, "straka.yaml",
            restart=(case / "straka.final.restart").resolve())
  ref = fresh(root / "ref_resumed")
  make_case_yaml(ref / "straka.yaml", final_only, nlim=later)
  run_plain(exe, ref, "straka.yaml")
  assert_equal_state(load_restart(resumed / "straka.final.restart"),
                     load_restart(ref / "straka.final.restart"),
                     f"resume from cycle {n} to {later}")
  print(f"resume from cycle {n} to {later} equals the reference")

  # 3. A signal during the step that reaches an output time: the stopped run
  #    writes that output, and the resumed run writes the later ones only.
  #    The stock grid keeps each step long enough for the signal, sent when
  #    the step's cycle line appears, to land inside that step.
  periodic = [{"type": "restart", "dt": 20.0}]
  big = (64, 256)
  case = fresh(root / "stop_output")
  make_case_yaml(case / "straka.yaml", periodic, cells=big)
  for attempt in range(3):
    text = run_until_signal(exe, case, "straka.yaml", signal.SIGTERM,
                            lambda f: f["time"] < 20.0 <= f["time"] + f["dt"])
    state = load_restart(case / "straka.final.restart")
    lines = [cycle_fields(l) for l in text.splitlines()
             if l.startswith("cycle=")]
    reach = next(f for f in lines if f["time"] < 20.0 <= f["time"] + f["dt"])
    if int(state["last_cycle"]) == reach["cycle"] + 1:
      break
    print(f"attempt {attempt}: stopped at cycle {int(state['last_cycle'])}, "
          f"the output step was {reach['cycle']}, retry")
    fresh(case)
    make_case_yaml(case / "straka.yaml", periodic, cells=big)
  else:
    raise AssertionError("could not place the signal in the output step")
  if float(state["last_time"]) < 20.0:
    raise AssertionError("the stopped run did not reach the output time")
  # 00000 is the initial output, written before the loop as in every run.
  written = sorted(p.name for p in case.glob("straka.0*.restart"))
  if written != ["straka.00000.restart", "straka.00001.restart"]:
    raise AssertionError(f"stopped run wrote {written}, expected the initial "
                         "and the first periodic restart exactly once")
  resumed = fresh(root / "resumed_output")
  make_case_yaml(resumed / "straka.yaml", periodic, tlim=65.0, cells=big)
  run_plain(exe, resumed, "straka.yaml",
            restart=(case / "straka.final.restart").resolve())
  written = sorted(p.name for p in resumed.glob("straka.0*.restart"))
  if written != ["straka.00002.restart", "straka.00003.restart"]:
    raise AssertionError(f"resumed run wrote {written}, expected the second "
                         "and third periodic restarts only")
  times = [float(load_restart(case / "straka.00001.restart")["last_time"])]
  times += [float(load_restart(resumed / f)["last_time"]) for f in written]
  for due, t in zip((20.0, 40.0, 60.0), times):
    if not due <= t < due + 2.0:
      raise AssertionError(f"periodic restart for {due} s written at {t} s")
  print(f"periodic restarts written once each at {times}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
