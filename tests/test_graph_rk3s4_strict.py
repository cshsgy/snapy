#!/usr/bin/env python3
"""rk3s4 in the capture allow-list: a four-stage integrator captures and
replays as rk2 and rk3 do. The dry Straka case of run_fp32_straka (ideal-moist
EOS with one species row and no limiter, hllc, anomaly storage), with
`integration.type: rk3s4` and the vertical implicit correction on
(implicit-scheme 1, the partial matrix, and 9, the full matrix), is run as
cuda-graph, strict, against eager, bitwise after every step, FP64. dt changes
every step. One capture per stage (four), replayed at every dt; a dt change
neither recaptures nor runs eager; a forced retry restores the step and
replays the same graphs. Every forward() of the graph block runs under
torch.cuda.set_sync_debug_mode("error").

Nothing on the capture path depends on the stage count: graphs are keyed per
(block, stage, segment), the flux register sizes its stage slots from the
integrator, the implicit correction reads its stage weight by index, and the
last-stage work keys off the number of stages. The test asserts the four
stages' captures, graphs and replays separately.

RED before the allow-list change: the strict cuda-graph case is refused at its
first launch ("integration type is rk3s4; capture allows rk2, rk3"), and the
block's capability lists that reason.

  python test_graph_rk3s4_strict.py
"""
import os
import sys
import tempfile

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR  # noqa: E402
from test_stage_executor_capture import KEYS, assert_equal, forward_both  # noqa: E402
from cuda_build import build_has_cuda, skip  # noqa: E402

DTS = (0.1, 0.05, 0.075, 0.1, 0.0625, 0.05, 0.08, 0.1)
NSTAGES = 4


def make_case(device, scheme, execution="eager", strict=False):
    os.environ["DEVICE"] = device.type
    os.environ["DEVICE_ID"] = "0"
    root = os.path.dirname(HERE)
    cfg = yaml.safe_load(open(os.path.join(root, "examples/straka.yaml")).read())
    moist = yaml.safe_load(open(os.path.join(HERE, "test_anomaly_storage.yaml")).read())
    cfg["reference-state"] = moist["reference-state"]
    cfg["species"] = moist["species"][:1]
    cfg["reactions"] = []
    cfg["distribute"]["nb2"] = 1
    cfg["outputs"] = []
    cfg["dynamics"].update(
        {
            "anomaly": True,
            "perturbation-flux": True,
            "precision": "float64",
            "riemann-solver": {"type": "hllc"},
        }
    )
    cfg["dynamics"]["equation-of-state"] = {
        "type": "ideal-moist",
        "limiter": False,
        "density-floor": 1.0e-10,
        "pressure-floor": 1.0e-10,
    }
    cfg["integration"]["type"] = "rk3s4"
    cfg["integration"]["ncycle_out"] = 0
    cfg["integration"]["implicit-scheme"] = scheme
    cfg["integration"]["execution"] = execution
    cfg["integration"]["execution-strict"] = strict
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(device)
    assert len(block.intg.stages) == NSTAGES, len(block.intg.stages)
    thermo = block.module("hydro.eos.thermo")
    rd = 8.31446261815324 * thermo.buffer("inv_mu")[0].item()
    cp = 3.5 * rd
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    temp = 300.0 - 9.8 * z / cp
    w[kIPR] = 1.0e5 * (temp / 300.0) ** (cp / rd)
    radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
    temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (rd * temp)
    ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)
    state, _ = block.initialize({"hydro_w": w, "scalar_r": ratio})
    return block, state


def check(scheme):
    cuda = torch.device("cuda")
    block, state = make_case(cuda, scheme, "cuda-graph", True)
    ref, expected = make_case(cuda, scheme)
    assert block.module("hydro.icorr") is not None
    pair = ((block, state), (ref, expected))
    where = ("rk3s4", scheme)

    cap = block.execution_capability(state)
    assert not cap["eager_reasons"], (where, cap["eager_reasons"])
    rows = cap["segments"]
    compute = [r for r in rows if not r["host"]]
    assert compute and all(r["capturable"] for r in compute), (where, rows)
    assert not any(r["reads_host_dt"] for r in rows), (where, rows)

    for step, dt in enumerate(DTS):
        forward_both(pair, dt)
        assert block.check_redo(state) == ref.check_redo(expected) == 0, (where, step)
        assert_equal(state, expected, (where, "dt", step, dt))
        if step == 0:  # the solve did something: the case is not vacuous
            corr = ref.module("hydro.icorr").buffer("corr")
            assert corr.numel() > 0 and corr.abs().max().item() > 0, where
    fb = [b.module("hydro.icorr").buffer("fp64_fallbacks").item() for b in (block, ref)]
    assert fb[0] == fb[1], (where, fb)

    report = block.execution_report()
    assert report["eager"] == 0, (where, report)
    assert report["captures"] == NSTAGES, (where, report)
    assert report["graphs"] == NSTAGES, (where, report)
    assert report["replays"] == NSTAGES * len(DTS), (where, report)
    assert report["cuts"] == 0, (where, "a one-block Cartesian case has no host step inside its graphs", report)

    # a forced retry restores the step; other dt values replay the same graphs
    before = {k: state[k].clone() for k in ("hydro_u", "scalar_s")}
    forward_both(pair, 0.1)
    for fields in (state, expected):
        fields["hydro_u"][0, 0, 20, 20] = float("nan")
    assert block.check_redo(state) == ref.check_redo(expected) == 1, where
    for k, v in before.items():
        assert torch.equal(state[k], v), (where, "restore", k)
        assert torch.equal(expected[k], v), (where, "restore eager", k)
    for dt in (0.05, 0.07):
        forward_both(pair, dt)
        assert block.check_redo(state) == ref.check_redo(expected) == 0, where
        assert_equal(state, expected, (where, "after retry", dt))
    report = block.execution_report()
    assert report["captures"] == NSTAGES, (where, report)
    assert report["replays"] == NSTAGES * (len(DTS) + 3), (where, report)
    assert report["eager"] == 0, (where, report)
    assert report["cuts"] == 0, (where, report)
    print(f"rk3s4 implicit-scheme {scheme}: one capture per stage ({NSTAGES}), "
          f"{len(set(DTS)) + 1} dt values bitwise:", report, flush=True)


def check_cpu_runs():
    """the CPU part: rk3s4 with the implicit correction steps eagerly (no graph)"""
    cpu = torch.device("cpu")
    block, state = make_case(cpu, 1)
    for dt in DTS[:2]:
        for stage in range(NSTAGES):
            block.forward(state, dt, stage)
        assert block.check_redo(state) == 0
    assert all(torch.isfinite(state[k]).all() for k in KEYS if k in state)
    print("cpu: rk3s4 with implicit-scheme 1 steps eagerly", flush=True)


def main():
    check_cpu_runs()
    if not build_has_cuda():
        skip("CUDA unavailable")
    for scheme in (1, 9):
        check(scheme)
    print(*KEYS, "equal; PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
