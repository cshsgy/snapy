#!/usr/bin/env python3
"""Lane 3 (moist perturbation rows), promise: a moist FP32 perturbation step
keeps every stored row in FP32, and the only dtype conversions inside a stage
are the water pair's FP64 combine (R2-5) and, in the last stage, the phase
step's FP64 solve (CANOE-79 option A: kintera upcasts the departures once per
step and casts the increment back) with the pair's write-back.

The deck is the reference-column fixture (dry + H2O + H2O(l), Bryan's
nucleation, a condensate-bearing reference) with `precision: float32`, hllc,
the EOS limiter, one tracer and a warm, moister bubble, so the phase step
condenses. The second step runs stage by stage under lane 2's probe
(test_perturbation_no_cast.py): every op whose floating tensors mix dtypes;
for _to_copy/copy_/to every tensor counts, otherwise tensors with more than
one element. Every stage holds exactly the water pair's stage conversions
(R2-5: the vapour and condensate rows are combined in FP64 from the FP32
rows, so the stored pair sum is kept to one FP32 unit): the three pair rows
up, the condensate down and up again for its cast residual, and the pair's
FP32 write-back; the last stage adds the solve's three conversions on the
interior cells, drho (1 + ny rows) and de up, the increment (1 + ny rows)
down, and the pair write-back's four (the condensate before and after its
increment and the vapour up, the vapour down). hydro_u, hydro_w, scalar_s
and scalar_r stay FP32. Two species rows that are not a vapour and its
condensate (H2O and NH3 vapours, no reactions) take the plain path: no
conversion in any stage. CPU, and CUDA when built. On CUDA the same deck
without the tracer (strict capture admits the limiter on a state without
scalars) runs four captured steps: one capture per stage, replayed after that
(the phase step leaves kintera's buffers where prepare_thermo put them, so no
step recaptures), and bitwise with the eager block.

  python test_perturbation_moist_no_cast.py
"""
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch.utils._python_dispatch import TorchDispatchMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR  # noqa: E402
from cuda_build import build_has_cuda  # noqa: E402

KEYS = ("hydro_u", "hydro_w", "scalar_s", "scalar_r")


class CastProbe(TorchDispatchMode):
    """records ops whose floating tensors mix dtypes (lane 2's rule)"""

    def __init__(self):
        super().__init__()
        self.casts = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        ins = [a for a in list(args) + list(kwargs.values())
               if isinstance(a, torch.Tensor) and a.is_floating_point()]
        outs = [o for o in (out if isinstance(out, (tuple, list)) else (out,))
                if isinstance(o, torch.Tensor) and o.is_floating_point()]
        convert = str(func.overloadpacket) in ("aten._to_copy", "aten.copy_",
                                               "aten.to")
        big = [t for t in ins + outs if convert or t.numel() > 1]
        if len({t.dtype for t in big}) > 1:
            self.casts.append((str(func.overloadpacket),
                               tuple(big[0].shape)))
        return out


def make_case(device, execution="eager", tracer=True, pair=True):
    os.environ["DEVICE"] = device.type
    os.environ["DEVICE_ID"] = "0"
    cfg = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
    cfg["dynamics"].update({"precision": "float32",
                            "riemann-solver": {"type": "hllc"}})
    if not pair:
        # two species rows that are not a vapour and its condensate: H2O
        # and NH3, both vapours, no reactions (R2-5: the plain path); a
        # species without a reaction needs its phase to get a row
        cfg["species"] = cfg["species"][:2] + [
            {"name": "NH3", "composition": {"N": 1, "H": 3},
             "cv_R": 2.5, "u0_R": 0.}]
        for species in cfg["species"][1:]:
            species["phase"] = "gas"
        cfg.pop("reactions", None)
    if tracer:
        cfg["scalar"] = {"nvar": 1, "names": ["tracer"]}
    cfg["outputs"] = []
    cfg["integration"].update({"execution": execution,
                               "execution-strict": execution != "eager"})
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(device)
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    rd, cp, g = 287.0, 1004.5, 9.8
    exner = 1.0 - g * z / (cp * 300.0)
    temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
    r = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
    bubble = torch.where(r <= 1, torch.cos(0.5 * torch.pi * r) ** 2, 0.0)
    w[kIPR] = 1.0e5 * exner ** (cp / rd)
    w[kIDN] = w[kIPR] / (rd * (temp + bubble))
    w[kICY] = (1.0e-2 - 9.0e-3 * (z / 6.4e3).clamp(0, 1)) * (1.0 + 0.3 * bubble)
    if not pair:
        w[kICY + 1] = 1.0e-3 * (1.0 + 0.3 * bubble)
    init = {"hydro_w": w}
    if tracer:
        init["scalar_r"] = torch.zeros_like(w[:1]) + (z / 6.4e3).clamp(0, 1)
    state, _ = block.initialize(init)
    return block, state


def check_capture():
    cuda = torch.device("cuda")
    graph, gs = make_case(cuda, "cuda-graph", tracer=False)
    eager, es = make_case(cuda, tracer=False)
    nst, dt = len(graph.intg.stages), 0.2
    for n in range(4):
        for b, st in ((graph, gs), (eager, es)):
            for s in range(nst):
                b.forward(st, dt, s)
            assert b.check_redo(st) == 0
        for k in ("hydro_u", "hydro_w"):
            assert torch.equal(gs[k], es[k]), (n, k)
    report = graph.execution_report()
    assert report["eager"] == 0 and report["captures"] == nst, report
    print("cuda: four captured moist FP32 steps, one capture per stage, "
          "bitwise with eager:", report, flush=True)


def check(device):
    block, state = make_case(device)
    nst, dt = len(block.intg.stages), 0.2
    # the first step converts the FP64 masters into their FP32 copies once
    for s in range(nst):
        block.forward(state, dt, s)
    assert block.check_redo(state) == 0
    # the solve runs on the interior cells, the shape prepare_thermo gives
    # kintera (so a capture keeps its buffers)
    cells = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
    cells = cells["geometry"]["cells"]
    inner = (cells["nx3"], cells["nx2"], cells["nx1"])
    rows = (1 + state["hydro_u"].shape[0] - kICY,) + inner
    solve = Counter({("aten._to_copy", rows): 2, ("aten._to_copy", inner): 1})
    # R2-5: the water pair (vapour, condensate) is combined in FP64 every
    # stage over the whole block, and written back in FP32 after the solve
    full = tuple(state["hydro_u"].shape[1:])
    pair_stage = Counter({("aten._to_copy", (2,) + full): 3,
                          ("aten._to_copy", full): 2,
                          ("aten.copy_", (2,) + full): 1})
    pair_write_back = Counter({("aten._to_copy", inner): 4})
    counts = []
    for s in range(nst):
        probe = CastProbe()
        with probe:
            block.forward(state, dt, s)
        got = Counter(probe.casts)
        counts.append(len(probe.casts))
        want = pair_stage + (solve + pair_write_back if s == nst - 1
                             else Counter())
        assert got == want, (device, s, got.most_common(12))
    assert block.check_redo(state) == 0
    for k in KEYS:
        assert state[k].dtype == torch.float32, (k, state[k].dtype)
    print(f"{device}: cross-dtype ops per stage {counts} (the water pair's "
          "FP64 combine every stage; the last adds the phase step's FP64 "
          "solve and the pair write-back); stored rows FP32", flush=True)


def check_non_pair(device):
    """two species rows that are not a vapour and its condensate take the
    plain path: no conversion in any stage (no reactions, so no solve)"""
    block, state = make_case(device, pair=False)
    assert state["hydro_u"].shape[0] == kICY + 2
    nst, dt = len(block.intg.stages), 0.2
    for s in range(nst):
        block.forward(state, dt, s)
    assert block.check_redo(state) == 0
    counts = []
    for s in range(nst):
        probe = CastProbe()
        with probe:
            block.forward(state, dt, s)
        counts.append(len(probe.casts))
        assert not probe.casts, (device, s,
                                 Counter(probe.casts).most_common(12))
    assert block.check_redo(state) == 0
    for k in KEYS:
        assert state[k].dtype == torch.float32, (k, state[k].dtype)
    print(f"{device}: two vapours, no condensate: cross-dtype ops per stage "
          f"{counts} (the plain path); stored rows FP32", flush=True)


def main():
    check(torch.device("cpu"))
    check_non_pair(torch.device("cpu"))
    if build_has_cuda():
        check(torch.device("cuda"))
        check_non_pair(torch.device("cuda"))
        check_capture()


if __name__ == "__main__":
    main()
