"""#419 L4.3 'Moving Straka and compatibility' for lane 4 (Sihe, 12-23): the dry ideal-moist/HLLC Straka
variant of tests/test_perturbation_no_cast.py (examples/straka.yaml with one dry species, ideal-moist EOS,
HLLC, reference column theta = 300 K / p = 1e5), single block, stock 64x256 grid, cold bubble as the probe.
Tracers: profile r = clamp(z/6400) (the probe's), uniform r = 1e-3 (companion), pulse r = 1e-3 * bubble shape.
Arms: keyon32 (key on, FP32 flow, FP64 tracers), keyon32tr32 (+ FP32 tracers), keyon64 (key on, FP64 =
'the same discrete FP64 perturbation run'), total64 (key off, total form FP64). Runs to --tlim with the last
step clipped to land exactly on tlim; saves the owned tracer ratios, dry density and totals for compare_straka.py.
  python straka_l4.py --snapy <tree> --arm keyon32 --device cuda --tlim 300 --out x.json --state-out x.pt
"""
import argparse, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True)
ap.add_argument("--arm", required=True, choices=["keyon32", "keyon32tr32", "keyon64", "total64"])
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--tlim", type=float, default=300.0)
ap.add_argument("--max-steps", type=int, default=100000)
ap.add_argument("--out", default=None)
ap.add_argument("--state-out", default=None)
ap.add_argument("--deckdir", default=None)
a = ap.parse_args()
os.environ["DEVICE"] = a.device
os.environ["DEVICE_ID"] = "0"
import torch, yaml  # noqa: E402
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR  # noqa: E402

CP, RD = 1004.5, 287.0
cfg = yaml.safe_load(Path(a.snapy, "examples", "straka.yaml").read_text())
cfg["distribute"]["nb2"] = 1
cfg["outputs"] = []
cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
cfg["species"] = [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01}, "cv_R": 2.5}]
eos = cfg["dynamics"]["equation-of-state"]
cfg["dynamics"]["equation-of-state"] = {"type": "ideal-moist", "limiter": eos.get("limiter", False),
                                        "density-floor": eos["density-floor"], "pressure-floor": eos["pressure-floor"]}
cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
if a.arm == "total64":
    cfg["dynamics"].update({"perturbation": False, "precision": "float64"})
    cfg["dynamics"].pop("reference-column", None)
else:
    cfg["dynamics"]["reference-column"] = {"pressure": 1.0e5, "potential-temperature": [300.0]}
    cfg["dynamics"].update({"perturbation": True, "precision": "float64" if a.arm == "keyon64" else "float32"})
    if a.arm == "keyon32tr32":
        cfg["dynamics"]["tracer-precision"] = "float32"
cfg["scalar"] = {"nvar": 3, "names": ["profile", "uniform", "pulse"]}
cfg["integration"].update({"ncycle_out": 0, "nlim": a.max_steps, "tlim": a.tlim})
deck_text = yaml.safe_dump(cfg, sort_keys=True)
deck_sha = hashlib.sha256(deck_text.encode()).hexdigest()
if a.deckdir:
    Path(a.deckdir).mkdir(parents=True, exist_ok=True)
    Path(a.deckdir, f"straka_{a.arm}.yaml").write_text(deck_text)
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
    f.write(deck_text)
try:
    block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
finally:
    os.unlink(f.name)
dev = torch.device(a.device)
block.to(dev)
z = block.module("coord").buffer("x1v").view(1, 1, -1)
x = block.module("coord").buffer("x2v").view(1, -1, 1)
w = block.module("hydro").buffer("D").double().clone().zero_()
temp = 300.0 - 9.8 * z / CP
w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
w[kIDN] = w[kIPR] / (RD * temp)
tr = torch.zeros((3,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device)
tr[0] = (z / 6400.0).clamp(0.0, 1.0)
tr[1] = 1.0e-3
tr[2] = 1.0e-3 * torch.where(radius <= 1, 0.5 * (torch.cos(torch.pi * radius) + 1.0), torch.zeros_like(radius))
state, _ = block.initialize({"hydro_w": w, "scalar_r": tr})
ng = cfg["geometry"]["cells"]["nghost"]
def owned(t):
    sl = [slice(None)] + [slice(ng, n - ng) if n > 2 * ng else slice(None) for n in t.shape[1:]]
    return t[tuple(sl)]
vol = block.module("coord").cell_volume().double()
vol_o = owned(vol.unsqueeze(0))[0] if vol.dim() == 3 else vol
def rho_d():
    return owned(block.total_u(state["hydro_u"].double()))[kIDN]
def ratios():
    return owned(state["scalar_s"].double()) / rho_d()
nst = {"rk3": 3, "rk3s4": 4, "rk2": 2}[cfg["integration"]["type"]]
r_init = ratios().clone()
anomaly = bool(block.anomaly())
def dep_frac():
    if not anomaly:
        return 0.0
    return float((owned(state["hydro_u"].double())[kIDN].abs() / rho_d()).max())
D_hist = [dep_frac()]
u64, u32 = 2.0 ** -53, 2.0 ** -24
neg_min, neg_first = 0.0, None
r_range0 = [float(r_init[j].max() - r_init[j].min()) for j in range(3)]
I0 = [float((owned(state["scalar_s"].double())[j] * vol_o).sum()) for j in range(3)]
drift = {}
t, n, t0, neg = 0.0, 0, time.time(), 0
while t < a.tlim - 1e-12 and n < a.max_steps:
    dt = block.max_time_step(state)
    dtv = float(dt)
    clipped = False
    if t + dtv > a.tlim:
        dtv = a.tlim - t; clipped = True
    for s in range(nst):
        block.forward(state, dtv, s)
        so = owned(state["scalar_s"])
        k_neg = int((so < 0).sum())
        if k_neg:
            neg += k_neg; neg_min = min(neg_min, float(so.min()))
            if neg_first is None:
                neg_first = [n + 1, s]
    assert block.check_redo(state) == 0, f"step {n + 1}: redo"
    t += dtv; n += 1
    D_hist.append(dep_frac())
    if n in (1, 100):
        r = ratios()
        cd = float((r[1] / r_init[1] - 1.0).abs().max())
        k = 64 if n == 1 else 640
        D0N = max(D_hist[: n + 1]); D1N = max(D_hist[1: n + 1])
        if a.arm == "keyon32":
            lim = k * (u64 + u32 * D0N)
        elif a.arm == "keyon32tr32":
            lim = k * u32
        else:
            lim = k * u64
        drift[f"N{n}"] = {"t": t, "uniform_cell_drift": cd, "uniform_drift_vs_mean": float((r[1] / float(r_init[1].mean()) - 1.0).abs().max()),
                          "rule_D_0N": D0N, "rule_D_1N": D1N, "rule_limit": lim, "rule_headroom": lim / cd if cd > 0 else float("inf"),
                          "rule_pass": cd <= lim, "rule": "k(u64+u32 D) keyon32 / k u32 keyon32tr32 / k u64 FP64 arms; D at step ends over 0..N"}
r = ratios()
I = [float((owned(state["scalar_s"].double())[j] * vol_o).sum()) for j in range(3)]
res = {"arm": a.arm, "device": a.device, "deck_sha256": deck_sha, "tlim": a.tlim, "t_end": t, "steps": n,
       "last_step_clipped": clipped, "dt_last": dtv, "hydro_u_dtype": str(state["hydro_u"].dtype),
       "scalar_s_dtype": str(state["scalar_s"].dtype), "anomaly": bool(block.anomaly()),
       "initial_ratio_range": r_range0, "inventory_rel_change": [abs(I[j] - I0[j]) / abs(I0[j]) for j in range(3)],
       "negative_cell_stages": neg, "negative_min_s": neg_min, "negative_first_step_stage": neg_first,
       "negatives_required_zero": a.arm == "keyon32", "negatives_pass": (neg == 0) if a.arm == "keyon32" else None,
       "uniform_drift": drift, "uniform_drift_rule_pass": all(v["rule_pass"] for v in drift.values()),
       "final_min_ratio": [float(r[j].min()) for j in range(3)], "final_max_ratio": [float(r[j].max()) for j in range(3)],
       "wall_s": time.time() - t0}
print(json.dumps(res, indent=1))
print("L4STRAKA_RESULT", a.arm, a.device, f"steps={n}", f"t={t:.3f}")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
if a.state_out:
    torch.save({"ratios": r.cpu(), "rho_d": rho_d().cpu(), "vol": vol_o.cpu(), "r_init": r_init.cpu(),
                "hydro_u_total": owned(block.total_u(state["hydro_u"].double())).cpu(), "t": t, "steps": n}, a.state_out)
