"""CUDA stage-graph capture count for lane 4 (Xinyue's recapture finding on #479): the dry ideal-moist/HLLC
Straka deck (limiter off, as stock) or the lane-4 gate deck with the limiter forced off, FP32 key on, FP64
tracers (keyon32), 20 steps; prints MeshBlock.execution_report() (captures / replays / eager / graphs) after
warm-up and at the end, plus ms/step. Run at caab0612 and at the fix head with the same command.
  python graph_count_l4.py --snapy <tree> --device cuda --deck straka|gate --arm keyon32 --steps 20
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--deck", default="straka", choices=["straka", "gate"])
ap.add_argument("--arm", default="keyon32", choices=["keyoff64", "keyon32", "keyon32tr32", "keyon64"])
ap.add_argument("--limiter", default="off", choices=["off", "on"])
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--execution", default=None, help="integration.execution override (e.g. graph, eager)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
os.environ["DEVICE"] = a.device; os.environ["DEVICE_ID"] = "0"
import torch, yaml  # noqa: E402
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR  # noqa: E402
CP, RD = 1004.5, 287.0
if a.deck == "straka":
    cfg = yaml.safe_load(Path(a.snapy, "examples", "straka.yaml").read_text())
    cfg["distribute"]["nb2"] = 1; cfg["outputs"] = []
    cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
    cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01}, "cv_R": 2.5}]
    eos = cfg["dynamics"]["equation-of-state"]
    cfg["dynamics"]["equation-of-state"] = {"type": "ideal-moist", "limiter": a.limiter == "on",
                                            "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
    cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
else:
    cfg = yaml.safe_load(Path(a.snapy, "tests", "test_reference_column.yaml").read_text())
    cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}; cfg["outputs"] = []
    cfg["species"] = [sp for sp in cfg["species"] if sp["name"] == "dry"]; cfg.pop("reactions", None)
    cfg["dynamics"]["equation-of-state"]["limiter"] = a.limiter == "on"
    if "reference-column" in cfg["dynamics"]:
        cfg["dynamics"]["reference-column"].pop("mass-fractions", None)
if a.arm == "keyoff64":
    cfg["dynamics"].update({"perturbation": False, "precision": "float64"}); cfg["dynamics"].pop("reference-column", None)
else:
    if a.deck == "straka":
        cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5, "potential-temperature": [300.0]}
    cfg["dynamics"].update({"perturbation": True, "precision": "float64" if a.arm == "keyon64" else "float32"})
    if a.arm == "keyon32tr32":
        cfg["dynamics"]["tracer-precision"] = "float32"
cfg["scalar"] = {"nvar": 2, "names": ["uniform", "pulse"]}
cfg["integration"].update({"ncycle_out": 0, "nlim": a.steps})
if a.execution:
    cfg["integration"]["execution"] = a.execution
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
    f.write(yaml.safe_dump(cfg, sort_keys=True))
try:
    block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
finally:
    os.unlink(f.name)
dev = torch.device(a.device); block.to(dev)
z = block.module("coord").buffer("x1v").view(1, 1, -1); x = block.module("coord").buffer("x2v").view(1, -1, 1)
w = block.module("hydro").buffer("D").double().clone().zero_()
if a.deck == "straka":
    temp = 300.0 - 9.8 * z / CP; w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
    radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
    temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (RD * temp); shape = torch.where(radius <= 1, 0.5 * (torch.cos(torch.pi * radius) + 1.0), torch.zeros_like(radius))
else:
    g = 9.8; exner = 1.0 - g * z / (CP * 300.0); temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
    rr = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
    shape = torch.where(rr <= 1, torch.cos(0.5 * torch.pi * rr) ** 2, torch.zeros_like(rr))
    w[kIPR] = 1.0e5 * exner ** (CP / RD); w[kIDN] = w[kIPR] / (RD * (temp + shape))
tr = torch.zeros((2,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device); tr[0] = 1.0e-3; tr[1] = 1.0e-3 * shape
state, _ = block.initialize({"hydro_w": w, "scalar_r": tr})
nst = {"rk3": 3, "rk3s4": 4, "rk2": 2}[cfg["integration"]["type"]]
def report():
    try:
        return dict(block.execution_report())
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}
def sync():
    if a.device == "cuda":
        torch.cuda.synchronize()
rep = {"arm": a.arm, "deck": a.deck, "limiter": a.limiter, "device": a.device, "steps": a.steps, "execution": a.execution,
       "report_start": report(), "per_step": []}
try:
    rep["capability"] = block.execution_capability(state)
except Exception as e:  # noqa: BLE001
    rep["capability"] = {"error": str(e)[:200]}
t_all = time.time()
for n in range(1, a.steps + 1):
    dt = block.max_time_step(state); sync(); t0 = time.time()
    for s in range(nst):
        block.forward(state, dt, s)
    sync(); ms = (time.time() - t0) * 1e3
    assert block.check_redo(state) == 0
    r = report(); rep["per_step"].append({"n": n, "ms": ms, **{k: r.get(k) for k in ("captures", "replays", "eager", "graphs")}})
rep["report_end"] = report(); rep["wall_s"] = time.time() - t_all
rep["ms_per_step_after_warmup"] = sum(p["ms"] for p in rep["per_step"][5:]) / max(1, len(rep["per_step"][5:]))
print(json.dumps(rep, indent=1))
print("L4GRAPH_RESULT", a.arm, a.deck, a.limiter, a.device, "captures", rep["report_end"].get("captures"), "replays", rep["report_end"].get("replays"), "graphs", rep["report_end"].get("graphs"), f"ms/step {rep['ms_per_step_after_warmup']:.2f}")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep, indent=1))
