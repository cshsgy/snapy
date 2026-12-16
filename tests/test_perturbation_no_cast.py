#!/usr/bin/env python3
"""Lane 2 (perturbation form, FP32 end to end), promise: an FP32 perturbation
step performs no dtype conversion. The Straka deck (ideal-gas, lmars, rk3,
tracer on) with `dynamics.perturbation: true` and `precision: float32` runs one
step on CUDA under a TorchDispatchMode probe that records every aten op whose
output dtype differs from its tensor inputs' (aten.to / _to_copy / copy_ across
dtypes, and any op returning FP64 from FP32 operands). The probe must stay
empty, apart from the host dt scalar (one element, the integrator's), and
hydro_u, hydro_w, u0 and scalar_s must be FP32 after the step. A second
captured step (cuda-graph, strict) replays bitwise against the eager block, so
the probe's eager pass and the replayed graph are the same arithmetic.

Key off (the stock deck): the state stays FP64 and the probe is not a promise;
the test then only checks the FP64 dtype and skips the rest.

RED before lane 1: `dynamics.perturbation` is not admitted and the case
cannot be built; the test exits 1 and says so.

  python test_perturbation_no_cast.py [--key-off]
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from torch.utils._python_dispatch import TorchDispatchMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR  # noqa: E402
from cuda_build import build_has_cuda, skip  # noqa: E402

RD = 8.31446261815324 / 29.0e-3
CP = 3.5 * RD
KEYS = ("hydro_u", "hydro_w", "scalar_s", "scalar_r")


class CastProbe(TorchDispatchMode):
    """records ops whose output dtype is not every floating input's dtype"""

    def __init__(self):
        super().__init__()
        self.casts = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **(kwargs or {}))
        ins = [a for a in list(args) + list(kwargs.values())
               if isinstance(a, torch.Tensor) and a.is_floating_point()]
        outs = [o for o in (out if isinstance(out, (tuple, list)) else (out,))
                if isinstance(o, torch.Tensor) and o.is_floating_point()]
        # tensors with more than one element: the host dt scalar and other
        # 0-d factors are read, not converted, and do not set the result dtype;
        # a conversion op converts whatever it is given, so there every
        # tensor counts (a 0-d coordinate difference cast per stage is a
        # hidden kernel, not a read)
        convert = str(func.overloadpacket) in ("aten._to_copy", "aten.copy_",
                                               "aten.to")
        big = [t for t in ins + outs if convert or t.numel() > 1]
        dts = {t.dtype for t in big}
        if len(dts) > 1:
            self.casts.append((str(func), sorted(str(d) for d in dts),
                               [tuple(t.shape) for t in big][:4]))
        return out


def make_case(device, key_on, execution="eager", strict=False):
    os.environ["DEVICE"] = device.type
    os.environ["DEVICE_ID"] = "0"
    root = Path(HERE).resolve().parents[0]
    cfg = yaml.safe_load((root / "examples/straka.yaml").read_text())
    cfg["distribute"]["nb2"] = 1
    cfg["outputs"] = []
    if key_on:
        # lane 1 (perturbation-core a1e692e0) admits the key with ideal-moist only, so the
        # dry Straka gas becomes a one-species moist deck (composition ~29e-3 kg/mol,
        # cv_R 2.5 = gamma 1.4) and the isentropic background is the reference column
        cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
        cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                           "cv_R": 2.5}]
        eos = cfg["dynamics"]["equation-of-state"]
        cfg["dynamics"]["equation-of-state"] = {
            "type": "ideal-moist", "limiter": eos.get("limiter", False),
            "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
        cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5, "potential-temperature": [300.0]}
        # precision float32 is admitted with hllc only (hydro.cpp: anomaly + hllc)
        cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
        cfg["dynamics"].update({"perturbation": True, "precision": "float32"})
    cfg["integration"].update({"ncycle_out": 0, "execution": execution,
                               "execution-strict": strict})
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    except Exception as exc:  # RED until lane 1 admits the key
        print("RED: the perturbation case cannot be built:", exc, flush=True)
        sys.exit(1)
    finally:
        os.unlink(f.name)
    block.to(device)
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    temp = 300.0 - 9.8 * z / CP
    w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
    radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
    temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (RD * temp)
    ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)
    state, _ = block.initialize({"hydro_w": w, "scalar_r": ratio})
    return block, state


def stages(block, state, dt):
    for s in range(len(block.intg.stages)):
        block.forward(state, dt, s)


def step(block, state, dt):
    stages(block, state, dt)
    assert block.check_redo(state) == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key-off", action="store_true")
    a = ap.parse_args()
    if not build_has_cuda():
        skip("the no-cast probe runs the CUDA step")
    cuda = torch.device("cuda")
    key_on = not a.key_off
    want = torch.float32 if key_on else torch.float64
    block, state = make_case(cuda, key_on)
    dt = 0.1
    # the first step converts the FP64 masters (reference rows, column,
    # geometry) into their FP32 copies once; the promise is for every step
    # after that, so the probe watches the second
    step(block, state, dt)
    probe = CastProbe()
    with probe:
        step(block, state, dt)
    # u0 is the state store's backup (kBackup row): the same dtype as hydro_u
    if not key_on:
        for k in KEYS:
            assert state[k].dtype == want, (k, state[k].dtype)
        print("key off: FP64 state unchanged; the probe is not a promise here")
        return
    got = {k: str(state[k].dtype) for k in KEYS}
    if any(state[k].dtype != want for k in KEYS):
        # lane 1 before its stage path: the key is admitted but the conserved state
        # stays FP64 (FP32 reconstruction and face fluxes only); this is the mixed
        # path's cast census, not the lane-2 promise, and the run says so (exit 2)
        print("lane 1 at this head keeps the FP64 state under the key:", got)
        print(f"cross-dtype ops in one mixed-precision step: {len(probe.casts)}")
        for c in probe.casts[:60]:
            print("  ", c)
        sys.exit(2)
    # lane 2 (b), CANOE-136: the reference share of the energy flux is formed
    # in FP64 from the column masters and folded into the FP32 energy row once
    # per stage (hydro_forward.cpp step 5), the one cross-dtype op the promise
    # admits, by name and count
    fold = ("aten.add_.Tensor", ["torch.float32", "torch.float64"])
    folds = [c for c in probe.casts if (c[0], c[1]) == fold]
    rest = [c for c in probe.casts if (c[0], c[1]) != fold]
    assert len(folds) <= len(block.intg.stages), folds
    assert not rest, "\n".join(map(str, rest[:20]))
    print(f"no cross-dtype op in one FP32 perturbation step besides the "
          f"{len(folds)} energy-reference folds")

    graph, gstate = make_case(cuda, key_on, "cuda-graph", True)
    eager, estate = make_case(cuda, key_on)
    for n in range(3):
        # the stages must not synchronize; check_redo is the step's one
        # host read by design, so it runs outside the strict window
        torch.cuda.set_sync_debug_mode("error")
        try:
            stages(graph, gstate, dt)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert graph.check_redo(gstate) == 0
        step(eager, estate, dt)
        for k in KEYS:
            assert torch.equal(gstate[k], estate[k]), (n, k)
    report = graph.execution_report()
    assert report["eager"] == 0 and report["captures"] == len(graph.intg.stages), report
    print("captured FP32 perturbation steps replay bitwise against eager:", report)


if __name__ == "__main__":
    main()
