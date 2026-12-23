#!/usr/bin/env python3
"""Lane-4 gates (CANOE-146) from the #419 design note, L4.3 'Carrier, donor and inventory':
on a closed two-tracer deck (uniform ratio + compact pulse) score after 1 and 100 accepted steps
  (a) inventory   |I_j(N)-I_j(0)|/I_j(0) <= 16 u_p (N=1), 160 u_p (N=100),  I_j = sum_i V_i s_ji in FP64
  (b) uniform drift  max_i |r_i/r_0 - 1| <= 64 u_p (N=1), 640 u_p (N=100),  r = s / rho_d (FP64)
  (c) bounds  s >= 0 exactly;  s <= B + k_p ulp_p(B), B = b rho_d in FP64, k_64 = 2, k_32 = 8,
      checked after every RK stage; worst excess in local ulps recorded before any repair
u_p is the unit roundoff of the TRACER dtype (2^-53 or 2^-24).
Deck: tests/test_reference_column.yaml (dry + H2O + H2O(l), 6.4 km, 32x4 cells) with a warm bubble,
two tracers and scalar.upper-bound b.  Arms: keyoff64 | keyon32 (tracers FP64 by #448) | keyon32tr32.
  python gates_l4.py --snapy <worktree> --arm keyon32 --device cuda --steps 100 --out results/x.json
"""
import argparse, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True, help="snapy source tree (for tests/test_reference_column.yaml)")
ap.add_argument("--arm", required=True, choices=["keyoff64", "keyon32", "keyon32tr32"])
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--bound", type=float, default=2.0e-3)
ap.add_argument("--r0", type=float, default=1.0e-3)
ap.add_argument("--deckdir", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--deck-only", action="store_true")
a = ap.parse_args()

os.environ["DEVICE"] = a.device
os.environ["DEVICE_ID"] = "0"
import torch, yaml  # noqa: E402
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR  # noqa: E402

base = Path(a.snapy, "tests", "test_reference_column.yaml")
cfg = yaml.safe_load(base.read_text())
cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}  # FP32 under the key admits ideal-moist + hllc only
if a.arm == "keyoff64":
    cfg["dynamics"]["perturbation"] = False
    cfg["dynamics"].pop("reference-column", None)
    cfg["dynamics"]["precision"] = "float64"
else:
    cfg["dynamics"]["perturbation"] = True
    cfg["dynamics"]["precision"] = "float32"
    if a.arm == "keyon32tr32":
        cfg["dynamics"]["tracer-precision"] = "float32"
cfg["scalar"] = {"nvar": 2, "names": ["uniform", "pulse"], "upper-bound": a.bound}
cfg["outputs"] = []
cfg["integration"]["nlim"] = a.steps
deck_text = yaml.safe_dump(cfg, sort_keys=True)
deck_sha = hashlib.sha256(deck_text.encode()).hexdigest()
if a.deckdir:
    Path(a.deckdir).mkdir(parents=True, exist_ok=True)
    Path(a.deckdir, f"{a.arm}.yaml").write_text(deck_text)
if a.deck_only:
    print("DECK", a.arm, deck_sha); sys.exit(0)
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
    f.write(deck_text)
try:
    block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
finally:
    os.unlink(f.name)
dev = torch.device(a.device)
block.to(dev)

# --- initial state: #448's warm-bubble column + two tracers ---
z = block.module("coord").buffer("x1v").view(1, 1, -1)
x = block.module("coord").buffer("x2v").view(1, -1, 1)
w = block.module("hydro").buffer("D").double().clone().zero_()
rd, cp, g = 287.0, 1004.5, 9.8
exner = 1.0 - g * z / (cp * 300.0)
temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
rr = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
bubble = torch.where(rr <= 1, torch.cos(0.5 * torch.pi * rr) ** 2, torch.zeros_like(rr))
w[kIPR] = 1.0e5 * exner ** (cp / rd)
w[kIDN] = w[kIPR] / (rd * (temp + bubble))
w[kICY] = (1.0e-2 - 9.0e-3 * (z / 6.4e3).clamp(0, 1)) * (1.0 + 0.3 * bubble)
tr = torch.zeros((2,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device)
tr[0] = a.r0                       # uniform ratio
tr[1] = a.bound * bubble           # compact pulse, peak exactly at the bound b
state, _ = block.initialize({"hydro_w": w, "scalar_r": tr})

ng = cfg["geometry"]["cells"]["nghost"]
def owned(t):
    sl = [slice(None)] + [slice(ng, n - ng) if n > 2 * ng else slice(None) for n in t.shape[1:]]
    return t[tuple(sl)]
vol = block.module("coord").cell_volume().double()
vol_o = owned(vol.unsqueeze(0))[0] if vol.dim() == 3 else vol
def rho_d():
    # FP64 from the stored departure (exact in FP64) plus the FP64 master reference:
    # total_u of an FP64 copy returns the FP64 reference; total_u(state) would be FP32-rounded under the key.
    return owned(block.total_u(state["hydro_u"].double()))[kIDN]
def inventory():
    s = owned(state["scalar_s"].double())
    return [float((s[j] * vol_o).sum()) for j in range(2)]

tdt = state["scalar_s"].dtype
u_p = 2.0 ** -24 if tdt == torch.float32 else 2.0 ** -53
k_p = 8 if tdt == torch.float32 else 2
def ulp_p(B):
    Bp = B.to(tdt)
    return (torch.nextafter(Bp, torch.full_like(Bp, float("inf"))) - Bp).double()

I0 = inventory()
r0 = owned(state["scalar_s"].double())[0] / rho_d()
r0_ref = float(r0.mean())
worst_excess_ulp, min_s, bound_viol, neg_cells = -math.inf, math.inf, 0, 0
nst = len(block.intg.stages)
report, t0 = {}, time.time()
for n in range(1, a.steps + 1):
    dt = block.max_time_step(state)
    for st in range(nst):
        block.forward(state, dt, st)
        s = owned(state["scalar_s"])
        B = a.bound * rho_d()
        exc = ((s.double() - B) / ulp_p(B)).max().item()
        worst_excess_ulp = max(worst_excess_ulp, exc)
        bound_viol += int((s.double() > B + k_p * ulp_p(B)).sum())
        mn = float(s.min()); min_s = min(min_s, mn); neg_cells += int((s < 0).sum())
    redo = block.check_redo(state)
    assert redo == 0, f"step {n}: check_redo={redo}"
    if n in (1, a.steps):
        I = inventory()
        inv_rel = [abs(I[j] - I0[j]) / abs(I0[j]) for j in range(2)]
        r = owned(state["scalar_s"].double())[0] / rho_d()
        drift = float((r / r0_ref - 1.0).abs().max())
        lim_inv = 16 * u_p if n == 1 else 160 * u_p
        lim_drift = 64 * u_p if n == 1 else 640 * u_p
        dep = owned(state["hydro_u"].double())[kIDN]
        dep_ratio = float((dep.abs() / rho_d()).max())
        report[f"N{n}"] = {"max_dep_ratio": dep_ratio, "u32_times_dep_ratio": (2.0 ** -24) * dep_ratio,
                           "inventory_rel": inv_rel, "inventory_limit": lim_inv,
                           "inventory_pass": all(v <= lim_inv for v in inv_rel),
                           "uniform_drift": drift, "drift_limit": lim_drift, "drift_pass": drift <= lim_drift,
                           "dt": float(dt)}
res = {"arm": a.arm, "device": a.device, "steps": a.steps, "bound": a.bound, "r0": a.r0,
       "deck_sha256": deck_sha, "hydro_u_dtype": str(state["hydro_u"].dtype), "scalar_s_dtype": str(tdt),
       "u_p": u_p, "k_p": k_p, "I0": I0, "gates": report,
       "rho_d_formed": "float64 = total_u(hydro_u.double()): FP64 departure + FP64 reference",
       "rho_d_stored_departure_dtype": str(state["hydro_u"].dtype),
       "total_u_state_dtype": str(block.total_u(state).dtype),
       "rho_d_fp32total_vs_fp64_rel": float(((block.total_u(state).double() - block.total_u(state["hydro_u"].double()).double())[kIDN].abs().max() / block.total_u(state["hydro_u"].double())[kIDN].abs().max())),
       "bounds": {"min_s": min_s, "negative_cells": neg_cells, "worst_excess_ulp": worst_excess_ulp,
                  "violations_over_k_ulp": bound_viol,
                  "pass": neg_cells == 0 and bound_viol == 0},
       "wall_s": time.time() - t0, "anomaly": bool(block.anomaly())}
res["all_pass"] = all(report[k]["inventory_pass"] and report[k]["drift_pass"] for k in report) and res["bounds"]["pass"]
print(json.dumps(res, indent=1))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
print("L4GATES_RESULT", a.arm, a.device, "PASS" if res["all_pass"] else "FAIL")
