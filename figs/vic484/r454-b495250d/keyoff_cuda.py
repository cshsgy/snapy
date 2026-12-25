"""#453 CPU seat: key-off bitwise, #455 87728a74 options off (pkg_head -> pkg_455off) vs main 4f27e4d7 (pkg_main).

Builds the same Straka deck (examples/straka.yaml, key OFF) under one snapy package,
integrates STEPS steps and dumps hydro_u / hydro_w / scalar_s / scalar_r to .npy.
Arms: precision float64 (plain) and precision float32 (no perturbation), both with
the deck's tracer. Driver mode runs this file twice (pkg_head, pkg_main) and
compares the dumps with numpy.array_equal.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

W = Path("$WS")
E = W / "aam/r454/b495"
TREE = W / "dev/snapy-484"
KP = W / "aam/r469/pkg_kintera_cu278"
HP = W / "aam/w1x/pkg_pyharp_main"
STEPS = 12
ARMS = tuple(os.environ["KEYOFF_ARMS"].split(",")) if os.environ.get("KEYOFF_ARMS") else ("float64", "pert64", "pert32optin", "moistvic")
KEYS = ("hydro_u", "hydro_w", "scalar_s", "scalar_r")


def worker(arm, out):
    import numpy as np
    import torch
    import yaml
    from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR
    RD = 8.31446261815324 / 29.0e-3
    CP = 3.5 * RD
    os.environ["DEVICE"] = "cuda"
    os.environ["DEVICE_ID"] = "0"
    torch.manual_seed(0)
    cfg = yaml.safe_load((TREE / "examples/straka.yaml").read_text())
    cfg["distribute"]["nb2"] = 1
    cfg["outputs"] = []
    cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
    if arm in ("pert64", "pert32optin"):
        # dry ideal-moist + reference column + perturbation (as test_perturbation_no_cast)
        cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
        cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                           "cv_R": 2.5}]
        eos = cfg["dynamics"]["equation-of-state"]
        cfg["dynamics"]["equation-of-state"] = {
            "type": "ideal-moist", "limiter": eos.get("limiter", False),
            "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
        cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5, "potential-temperature": [300.0]}
        cfg["dynamics"]["perturbation"] = True
    if arm == "moistvic":
        # the PR's own contact deck (tests/test_vic_counterflow.py CASE) with the
        # key omitted, driven exactly as check_contact() does but without the
        # cancel_counterflow() attribute assert (absent on main)
        import importlib.util, sys as _sys
        _sys.path.insert(0, str(TREE / "tests"))
        spec = importlib.util.spec_from_file_location("tvc", TREE / "tests/test_vic_counterflow.py")
        tvc = importlib.util.module_from_spec(spec); spec.loader.exec_module(tvc)
        cfg = yaml.safe_load(tvc.CASE)
        mesh = tvc.make_mesh(cfg)
        block = mesh.blocks[0]
        block.to(torch.device("cuda"))
        sl = tuple(block.part((0, 0, 0), False))
        w = torch.zeros_like(dict(block.named_buffers())["hydro.D"])[sl].contiguous()
        w[6, ..., :24], w[6, ..., 24:] = 0.65, 0.05
        md = 0.85 * 0.002016 + 0.15 * 0.004002602
        w[5] = (1 - w[6]) * (0.15 * 0.004002602 / md)
        w[4] = 1.0e5
        eos = block.module("hydro.eos")
        w[0] = 1.0
        w[0] = eos.compute("W->T", (w,)) / 348.0
        w[1:4] = 5.0e-5 * torch.randn(w[1:4].shape, dtype=w.dtype, generator=torch.Generator().manual_seed(12)).to(w.device)
        state = tvc.initialize(mesh, w)
        for step in range(STEPS):
            mesh.set_cycle(step + 1)
            assert float(mesh.max_time_step(state)) >= 110.0
            for stage in range(3):
                mesh.forward(state, 110.0, stage)
            if mesh.check_redo(state):
                print(f"REDO_FLAG at step {step + 1}: state kept as is (key off, both packages must agree)", flush=True)
                break
        out.mkdir(parents=True, exist_ok=True)
        for k in ("hydro_u", "hydro_w"):
            t = state[0][k].detach().cpu()
            np.save(out / f"{k}.npy", t.numpy())
            print(f"{arm} {k} {tuple(t.shape)} {t.dtype} finite={bool(torch.isfinite(t).all())}", flush=True)
        print(f"WORKER_OK {arm} steps={STEPS} dt=110", flush=True)
        return
    if arm == "pert32optin":
        cfg["dynamics"]["precision"] = "float32"
        if os.environ.get("KEYOFF_TAG") == "head":
            pass  # tracer-precision key exists only on #448; not on eb9acf0b/4f27e4d7
    cfg["integration"].update({"ncycle_out": 0})
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(torch.device("cuda"))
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
    nst = len(block.intg.stages)
    for _ in range(STEPS):
        dt = block.max_time_step(state)
        for s in range(nst):
            block.forward(state, dt, s)
        assert block.check_redo(state) == 0
    out.mkdir(parents=True, exist_ok=True)
    for k in KEYS:
        t = state[k].detach().cpu()
        np.save(out / f"{k}.npy", t.numpy())
        print(f"{arm} {k} {tuple(t.shape)} {t.dtype} finite={bool(torch.isfinite(t).all())}", flush=True)
    print(f"WORKER_OK {arm} steps={STEPS} dt_last={float(dt):.6e}", flush=True)


def driver():
    import numpy as np
    base = E / "keyoff"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4",
               PATH=f"{W}/.venv/bin:" + os.environ.get("PATH", ""))
    for tag in ("head", "main"):
        for arm in ARMS:
            out = base / tag / arm
            e = dict(env, PYTHONPATH=f"{E}/pkg_{tag}:{HP}:{KP}", KEYOFF_TAG=tag)
            log = open(base / f"{tag}_{arm}.log", "w") if base.mkdir(parents=True, exist_ok=True) is None else None
            rc = subprocess.run([f"{W}/.venv/bin/python", __file__, "--worker", arm, "--out", str(out)],
                                env=e, cwd="/tmp", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
            log.close()
            print(f"RUN {tag} {arm} rc={rc}", flush=True)
    for arm in ARMS:
        for k in (("hydro_u", "hydro_w") if arm == "moistvic" else KEYS):
            a = np.load(base / "head" / arm / f"{k}.npy")
            b = np.load(base / "main" / arm / f"{k}.npy")
            eq = a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
            maxd = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.shape == b.shape else float("nan")
            print(f"COMPARE {arm} {k} dtype_head={a.dtype} dtype_main={b.dtype} array_equal={eq} max|diff|={maxd:.3e}", flush=True)
    print("DRIVER_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, Path(a.out))
    else:
        driver()
