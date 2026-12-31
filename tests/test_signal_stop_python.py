#!/usr/bin/env python3
"""A stop signal ends the Python driver loop after the step it lands in (#510).

The driver loop is `while not block.stop(cycle, time)`. A SIGTERM sent to the process during a
step is remembered by check_redo, which still accepts the step (returns 0); the driver then
advances the cycle and the time as usual and stop() ends the loop, so the final state carries
the label of the step that was accepted. The run that gets the signal must match the reference
run with that cycle limit exactly. snapy's signal flags are process-wide and never cleared, so
the reference runs first; afterwards a Mesh built in the same process sees the flag at its first
check_redo and stops after its first accepted step, which checks Mesh.stop the same way.

  python test_signal_stop_python.py
"""
import os
import signal
import sys
import tempfile

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STOP_AT = 6  # cycles: the reference's nlim and the cycle the signal lands in


def deck(nlim):
    with open(os.path.join(HERE, "..", "examples", "straka.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["geometry"]["cells"].update(nx1=16, nx2=64)
    cfg["distribute"]["nb2"] = 1
    cfg["integration"].update(nlim=nlim, tlim=1.0e5, ncycle_out=0)
    cfg["outputs"] = []
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=os.getcwd()) as f:
        yaml.safe_dump(cfg, f)
        return f.name, cfg


def initial_state(block, cfg):
    """The Straka bubble on the block (dry ideal gas)."""
    from snapy import kIDN, kIPR

    problem = {k: float(v) for k, v in cfg["problem"].items()}  # yaml reads 1.e5 as a string
    rd = 8.31446261815324 / float(cfg["dynamics"]["equation-of-state"]["weight"])
    cp = 3.5 * rd
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    temp = problem["Ts"] - 9.8 * z / cp
    w[kIPR] = problem["p0"] * (temp / problem["Ts"]) ** (cp / rd)
    radius = (((x - problem["xc"]) / problem["xr"]) ** 2
              + ((z - problem["zc"]) / problem["zr"]) ** 2).sqrt()
    temp = temp + torch.where(radius <= 1, 0.5 * problem["dT"] * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (rd * temp)
    ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)  # the deck's one tracer
    return {"hydro_w": w, "scalar_r": ratio}


def make_block(nlim):
    from snapy import MeshBlock, MeshBlockOptions

    path, cfg = deck(nlim)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(path))
    finally:
        os.unlink(path)
    state, _ = block.initialize(initial_state(block, cfg))
    return block, state, cfg


def run(block, state, signal_at=None):
    """The driver loop; signal_at: the cycle whose step gets SIGTERM before check_redo.

    Returns (cycle, time, record) with record = per step (cycle, check_redo, stop_requested(),
    stop(cycle, time) at the driver's point after the step)."""
    record = []
    cycle, time = block.cycle(), 0.0
    while not block.stop(cycle, time):
        dt = block.max_time_step(state)
        for stage in range(len(block.intg.stages)):
            block.forward(state, dt, stage)
        if cycle + 1 == signal_at:
            os.kill(os.getpid(), signal.SIGTERM)
        err = block.check_redo(state)
        if err != 0:
            raise AssertionError("step %d not accepted: check_redo %d" % (cycle + 1, err))
        block.inc_cycle()
        cycle += 1
        time += dt
        record.append((cycle, err, block.stop_requested(), block.stop(cycle, time)))
    return cycle, time, record


def mesh_arm():
    """A Mesh built after the signal: the flag is still set, so its first accepted step is its
    last, with the cycle and the time advanced past it."""
    from snapy import Mesh, MeshOptions

    path, cfg = deck(-1)
    try:
        mesh = Mesh(MeshOptions.from_yaml(path))
    finally:
        os.unlink(path)
    blocks = list(mesh.blocks)
    mesh_vars, _ = mesh.initialize([initial_state(b, cfg) for b in blocks])
    cycle, time = blocks[0].cycle(), 0.0
    if mesh.stop(cycle, time) or mesh.stop_requested():
        return ["Mesh.stop True before any step (cycle %d)" % cycle]
    steps = 0
    while not mesh.stop(cycle, time):
        dt = mesh.max_time_step(mesh_vars)
        for stage in range(len(blocks[0].module("intg").stages)):
            mesh.forward(mesh_vars, dt, stage)
        err = mesh.check_redo(mesh_vars)
        if err != 0:
            return ["Mesh step %d not accepted after the signal: check_redo %d" % (cycle + 1, err)]
        cycle += 1
        mesh.set_cycle(cycle)
        time += dt
        steps += 1
        if steps > 3:
            return ["Mesh.stop never True with the signal flag set"]
    print("mesh     stopped after %d step(s): cycle %d, time %.6g, stop_requested %s"
          % (steps, cycle, time, mesh.stop_requested()))
    failures = []
    if steps != 1 or cycle != blocks[0].cycle() or cycle != 1:
        failures.append("Mesh stopped after %d step(s), cycle %d (expected 1, 1)" % (steps, cycle))
    if not mesh.stop_requested() or time <= 0.0:
        failures.append("Mesh stop_requested %s, time %.6g after the stop" % (mesh.stop_requested(), time))
    return failures


def main():
    torch.set_num_threads(1)
    failures = []

    # before any step: neither the limits nor a signal stop the loop
    block, ref, _ = make_block(STOP_AT)
    print("start    stop(0, 0.0) %s, stop_requested %s" % (block.stop(0, 0.0), block.stop_requested()))
    if block.stop(0, 0.0) or block.stop_requested():
        failures.append("stop() or stop_requested() True before any step")
    cycle, time, record = run(block, ref)
    print("reference nlim %d: cycle %d, time %.6g, stop_requested %s"
          % (STOP_AT, cycle, time, block.stop_requested()))
    if cycle != STOP_AT or block.stop_requested() or any(s for _, _, s, _ in record):
        failures.append("reference run: cycle %d, stop_requested %s" % (cycle, block.stop_requested()))

    # the signal run: limits well beyond the signal step, so only the signal can end the loop
    block, state, cfg = make_block(-1)
    nlim, tlim = cfg["integration"]["nlim"], float(cfg["integration"]["tlim"])
    print("signal   limits nlim %d, tlim %g (reference time %.6g)" % (nlim, tlim, time))
    if nlim >= 0 or tlim < 100.0 * time:
        failures.append("signal run limits nlim %d, tlim %g too close to the signal step" % (nlim, tlim))
    if block.stop(0, 0.0) or block.stop_requested():
        failures.append("signal run: stop() True before any step")
    cycle_s, time_s, record = run(block, state, signal_at=STOP_AT)
    print("signal   SIGTERM in step %d: cycle %d, time %.6g, stop_requested %s"
          % (STOP_AT, cycle_s, time_s, block.stop_requested()))
    for c, err, requested, stop in record:
        print("         step %d: check_redo %d, stop_requested %s, stop(cycle, time) %s"
              % (c, err, requested, stop))
    if cycle_s != STOP_AT:
        failures.append("the loop ended at cycle %d, expected %d (the step the signal landed in)"
                        % (cycle_s, STOP_AT))
    if not block.stop_requested() or not block.stop(cycle_s, time_s):
        failures.append("stop_requested %s, stop() %s after the signal"
                        % (block.stop_requested(), block.stop(cycle_s, time_s)))
    if [s for _, _, s, _ in record] != [False] * (STOP_AT - 1) + [True]:
        failures.append("stop_requested per step %s: must turn True in step %d only"
                        % ([s for _, _, s, _ in record], STOP_AT))
    if [s for _, _, _, s in record] != [False] * (STOP_AT - 1) + [True]:
        failures.append("stop(cycle, time) per step %s: must be False through step %d and True"
                        " after step %d" % ([s for _, _, _, s in record], STOP_AT - 1, STOP_AT))
    if time_s != time:
        failures.append("time %.17g differs from the reference %.17g" % (time_s, time))
    for key in ("hydro_u", "hydro_w"):
        if not torch.equal(state[key], ref[key]):
            failures.append("%s differs from the reference after %d accepted steps" % (key, STOP_AT))
    if block.cycle() != cycle_s:
        failures.append("block.cycle() %d != driver cycle %d" % (block.cycle(), cycle_s))

    failures += mesh_arm()
    for msg in failures:
        print("FAIL: %s" % msg)
    if failures:
        return 1
    print("PASS: a SIGTERM during step %d is accepted by check_redo and stop(cycle, time) ends the"
          " loop with cycle %d and the reference state (MeshBlock and Mesh)" % (STOP_AT, STOP_AT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
