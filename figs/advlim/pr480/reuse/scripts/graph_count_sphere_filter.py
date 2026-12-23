"""Cubed-sphere seam test for #479 (Xi, 1798038520): the six-panel cubed-sphere Mesh of tests/test_cubed_sphere_capture.py
(ideal-moist/HLLC, limiter off, 8x16x16 per panel) with the FP32 key on (dynamics.perturbation + precision float32,
reference column theta = 280 K / p = 1e5) and FP64 tracers (a tanh step in longitude + a uniform companion).
Runs --steps steps on CUDA with the default execution, records Mesh.execution_report() after every step and saves the
full state of all six panels (hydro_u, scalar_s as stored, plus FP64 totals) so two heads can be compared bitwise.
  python seam_state_l4.py --snapy <tree> --arm keyon32 --steps 10 --out x.json --state-out x.pt
"""
import argparse, hashlib, json, os, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True)
ap.add_argument("--arm", default="keyon32", choices=["keyon32", "keyon32tr32", "keyon64", "keyoff64"])
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--execution", default="cuda-graph")
ap.add_argument("--filter", choices=["on", "off"], default="on")  # #480: acoustic filter on the six-panel sphere
ap.add_argument("--cfl", type=float, default=None)
ap.add_argument("--scheme", type=int, default=9)
ap.add_argument("--out", default=None)
ap.add_argument("--state-out", default=None)
a = ap.parse_args()
os.environ["DEVICE"] = "cuda"; os.environ["DEVICE_ID"] = "0"
import torch, yaml  # noqa: E402
import snapy  # noqa: E402
from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1, kIV2, kIV3  # noqa: E402
NX, NX1 = 16, 8
d = {"reference-state": {"Tref": 0.0, "Pref": 1.0e5},
     "species": [{"name": "dry", "composition": {"O": 0.4200039819342909, "N": 1.560014790041652, "Ar": 0.01}, "cv_R": 2.5}],
     "geometry": {"type": "gnomonic-equiangle",
                  "bounds": {"x1min": 6.371e6, "x1max": 6.381e6, "x2min_pi": -0.25, "x2max_pi": 0.25, "x3min_pi": -0.25, "x3max_pi": 0.25},
                  "cells": {"nx1": NX1, "nx2": NX, "nx3": NX, "nghost": 3}},
     "distribute": {"layout": "cubed-sphere", "nb2": 1, "nb3": 1, "blocks_per_process": 6, "verbose": False},
     "dynamics": {"precision": "float64", "flux-covariance": True,
                  "equation-of-state": {"type": "ideal-moist", "limiter": False, "density-floor": 1.0e-10, "pressure-floor": 1.0e-10},
                  "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                                  "horizontal": {"type": "weno5", "scale": False, "shock": False}},
                  "riemann-solver": {"type": "hllc"}},
     "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting", "x2-inner": "custom", "x2-outer": "custom",
                                         "x3-inner": "custom", "x3-outer": "custom"}},
     "integration": {"type": "rk3", "cfl": 0.5, "implicit-scheme": 0, "nlim": a.steps, "ncycle_out": 0},
     "forcing": {"const-gravity": {"grav1": -9.8}},
     "scalar": {"nvar": 2, "names": ["tracer", "uniform"]}}
if a.arm == "keyoff64":
    d["dynamics"].update({"perturbation": False, "precision": "float64"})
else:
    d["dynamics"].update({"perturbation": True, "precision": "float64" if a.arm == "keyon64" else "float32",
                          "reference-column": {"pressure": 1.0e5, "potential-temperature": [280.0]}})
    if a.arm == "keyon32tr32":
        d["dynamics"]["tracer-precision"] = "float32"
d["dynamics"]["acoustic-filter"] = a.filter == "on"
d["integration"]["cfl"] = a.cfl if a.cfl is not None else (1.5 if a.filter == "on" else 0.5)
d["integration"]["implicit-scheme"] = a.scheme
if a.execution:
    d["integration"]["execution"] = a.execution
deck_text = yaml.safe_dump(d, sort_keys=True); deck_sha = hashlib.sha256(deck_text.encode()).hexdigest()
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
    f.write(deck_text)
try:
    opts = MeshOptions.from_yaml(f.name); opts.blocks_per_process(6); opts.set_local_horizontal_cells(NX, NX)
    mesh = Mesh(opts)
finally:
    os.unlink(f.name)
blocks = list(mesh.blocks)
for b in blocks:
    b.to(torch.device("cuda", 0))
mvars = []
rd, t0 = 287.0, 280.0
for ib, b in enumerate(blocks):
    coord = b.module("coord")
    beta, alpha = torch.meshgrid(coord.buffer("x3v").double(), coord.buffer("x2v").double(), indexing="ij")
    face = int(b.get_layout().loc_of(ib)[2])
    lon, lat = snapy.coord.cs_ab_to_lonlat(snapy.coord.get_cs_face_name(face), alpha, beta)
    z = coord.buffer("x1v").double().view(1, 1, -1) - 6.371e6
    bufs = dict(b.named_buffers())
    w = bufs["hydro.D"].double().clone().zero_()
    vel = torch.zeros((3,) + tuple(alpha.shape), dtype=torch.float64, device=alpha.device)
    vel[2] = 20.0 * torch.cos(lat)
    snapy.coord.cs_sph_to_contra_(vel, alpha, beta, face)
    bubble = (2.0 * torch.exp(-(((lon - 0.3) / 0.2) ** 2 + (lat / 0.2) ** 2)).unsqueeze(-1) * torch.exp(-((z - 5.0e3) / 2.0e3) ** 2))
    p = 1.0e5 * torch.exp(-9.8 * z / (rd * t0))
    w[kIPR] = p + 0.0 * bubble; w[kIDN] = p / (rd * (t0 + bubble))
    w[kIV1] = vel[0].unsqueeze(-1) + 0.0 * z; w[kIV2] = vel[1].unsqueeze(-1) + 0.0 * z; w[kIV3] = vel[2].unsqueeze(-1) + 0.0 * z
    s = bufs["scalar.D"].double().clone().zero_()
    s[0] = (0.5 + 0.5 * torch.tanh((lon - 0.2) / 0.1)).unsqueeze(-1) + 0.0 * z
    s[1] = 1.0e-3
    mvars.append({"hydro_w": w, "scalar_r": s})
mvars, _ = mesh.initialize(mvars)
ng = 3
def owned(t):
    return t[..., ng:-ng, ng:-ng, :] if t.dim() == 4 else t
def report():
    try:
        return dict(mesh.execution_report())
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}
nst = 3
per_step, t_all = [], time.time()
for n in range(1, a.steps + 1):
    dt = mesh.max_time_step(mvars); torch.cuda.synchronize(); ts = time.time()
    for s in range(nst):
        mesh.forward(mvars, dt, s)
    torch.cuda.synchronize(); ms = (time.time() - ts) * 1e3
    redo_n = mesh.check_redo(mvars)
    r = report(); per_step.append({"n": n, "dt": float(dt), "ms": ms, **{k: r.get(k) for k in ("captures", "replays", "eager", "graphs")}})
rep = report()

# FP64 retry columns taken (ImplicitHydro's fp64_fallbacks buffer), summed over the six panels; name candidates tried in order
fp64 = None
for nm in ("hydro.icorr.fp64_fallbacks", "hydro.picorr.fp64_fallbacks", "icorr.fp64_fallbacks", "fp64_fallbacks"):
    try:
        fp64 = sum(int(b.buffer(nm).item()) for b in blocks); fp64_name = nm; break
    except Exception:
        continue
print("FP64_RETRY_COLUMNS", fp64 if fp64 is not None else "unavailable", (fp64_name if fp64 is not None else ""))
state = {"deck_sha256": deck_sha, "arm": a.arm, "steps": a.steps, "blocks": []}
for ib, b in enumerate(blocks):
    v = mvars[ib]
    state["blocks"].append({"hydro_u": v["hydro_u"].detach().cpu(), "scalar_s": v["scalar_s"].detach().cpu(),
                            "hydro_u_total": b.total_u(v["hydro_u"].double()).detach().cpu(),
                            "anomaly": bool(b.anomaly())})
res = {"arm": a.arm, "deck_sha256": deck_sha, "steps": a.steps, "execution": a.execution, "report_end": rep, "per_step": per_step,
       "hydro_u_dtype": str(mvars[0]["hydro_u"].dtype), "scalar_s_dtype": str(mvars[0]["scalar_s"].dtype),
       "ms_per_step_after_warmup": sum(p["ms"] for p in per_step[3:]) / max(1, len(per_step[3:])), "wall_s": time.time() - t_all,
       "negative_tracer_cells": int(sum(int((owned(mv["scalar_s"]) < 0).sum()) for mv in mvars)),
       "nan_cells": int(sum(int(torch.isnan(mv["scalar_s"]).sum()) + int(torch.isnan(mv["hydro_u"]).sum()) for mv in mvars))}
print(json.dumps(res, indent=1))
print("FILTERSPHERE", f"filter={a.filter} cfl={d['integration']['cfl']} scheme={a.scheme} exec={a.execution}")
print("L4SEAM_RESULT", a.arm, f"steps={a.steps}", "captures", rep.get("captures"), "replays", rep.get("replays"), "eager", rep.get("eager"), "graphs", rep.get("graphs"), f"ms/step {res['ms_per_step_after_warmup']:.2f}", "neg", res["negative_tracer_cells"], "nan", res["nan_cells"])
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))
if a.state_out:
    torch.save(state, a.state_out)
