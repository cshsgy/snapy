"""#479 CUDA-seat arm (Xi 1798136104/1798136173): the tracer test deck that #479 adds (tests/test_reference_column.yaml + the overrides of
tests/test_perturbation_tracer_register.py: precision float32, hllc, one bounded tracer 'pulse', warm bubble), with the filter at cfl 1.5,
implicit-scheme 9 and the default implicit-precision. One column per package/precision; the end state is saved for cross-package comparison.
Usage: python arm_tracer.py --precision float32|float64 --steps 10 --device cuda --out DIR
Env: PYTHONPATH selects the snapy package (pkg_main5812 or pkg_479); the deck copy is stated in the report."""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
import torch, yaml
ap = argparse.ArgumentParser(); ap.add_argument("--precision", default="float32"); ap.add_argument("--steps", type=int, default=10); ap.add_argument("--device", default="cuda")
ap.add_argument("--out", required=True); ap.add_argument("--deck", default=str(Path(__file__).with_name("test_reference_column.yaml"))); ap.add_argument("--cfl", type=float, default=1.5); ap.add_argument("--scheme", type=int, default=9); ap.add_argument("--filter", default="on"); ap.add_argument("--key", default="on")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
os.environ["DEVICE"] = a.device; os.environ["DEVICE_ID"] = "0"
import snapy
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR
BOUND = 2.0e-3
cfg = yaml.safe_load(Path(a.deck).read_text())
cfg["dynamics"].update({"precision": a.precision, "riemann-solver": {"type": "hllc"}})
if a.filter == "on": cfg["dynamics"]["acoustic-filter"] = True
cfg["integration"]["cfl"] = a.cfl; cfg["integration"]["implicit-scheme"] = a.scheme
cfg["scalar"] = {"nvar": 1, "names": ["pulse"], "upper-bound": BOUND}; cfg["outputs"] = []
if a.key == "off":
    cfg["dynamics"].pop("perturbation", None); cfg["dynamics"].pop("reference-column", None)
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(cfg, f)
try: block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
finally: os.unlink(f.name)
dev = torch.device(a.device); block.to(dev)
z = block.module("coord").buffer("x1v").view(1, 1, -1); x = block.module("coord").buffer("x2v").view(1, -1, 1)
w = block.module("hydro").buffer("D").double().clone().zero_()
rd, cp, g = 287.0, 1004.5, 9.8
exner = 1.0 - g * z / (cp * 300.0); temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
r = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt(); bubble = torch.where(r <= 1, torch.cos(0.5 * torch.pi * r) ** 2, 0.0)
w[kIPR] = 1.0e5 * exner ** (cp / rd); w[kIDN] = w[kIPR] / (rd * (temp + bubble)); w[kICY] = (1.0e-2 - 9.0e-3 * (z / 6.4e3).clamp(0, 1)) * (1.0 + 0.3 * bubble)
pulse = torch.zeros_like(w[:1]) + BOUND * bubble
state, _ = block.initialize({"hydro_w": w, "scalar_r": pulse})
ng = cfg["geometry"]["cells"]["nghost"]; nst = len(block.intg.stages); vol = block.module("coord").cell_volume().double()
def interior(t): return t[..., ng:-ng, ng:-ng]
def tracer_amount():  # scalar_s is the conserved tracer density (rho_dry r); the interior tracer mass is sum s V
    s = interior(state["scalar_s"][0]).double(); return float((s * interior(vol)).sum())
def tracer_amount_old():  # the first posting's number: sum rho s V, i.e. density-weighted, not a conserved total
    rho = interior(state["hydro_w"][kIDN]).double(); s = interior(state["scalar_s"][0]).double(); return float((rho * s * interior(vol)).sum())
rows = []; neg = 0; smin = float("inf"); rejected = 0; amount0 = tracer_amount(); amount0_old = tracer_amount_old(); t = 0.0; t0 = time.perf_counter()
for n in range(a.steps):
    dt = block.max_time_step(state)
    for st in range(nst):
        block.forward(state, dt, st)
        s = interior(state["scalar_s"]); assert bool(torch.isfinite(s).all()); neg += int((s < 0).sum()); smin = min(smin, float(s.min()))
    redo = block.check_redo(state); rejected += int(redo != 0); t += dt
    rows.append(dict(step=n + 1, dt=dt, redo=int(redo), neg_cum=neg, smin=smin, amount_rel=(tracer_amount() - amount0) / amount0, smax=float(s.max())))
    print(f"STEP {n+1} dt={dt:.3f} redo={redo} neg_cum={neg} smin={smin:.3e} smax={float(s.max()):.3e} amount_rel={(tracer_amount()-amount0)/amount0:.3e}", flush=True)
if dev.type == "cuda": torch.cuda.synchronize()
bufs = dict(block.named_buffers()); reg = str(bufs["scalar.F1"].dtype)
summary = dict(precision=a.precision, device=a.device, steps=a.steps, t_end=t, cfl=a.cfl, scheme=a.scheme, filter=a.filter, hydro_u_dtype=str(state["hydro_u"].dtype), scalar_s_dtype=str(state["scalar_s"].dtype), tracer_register=reg,
               negative_cell_stages=neg, smin=smin, rejected_steps=rejected, amount_rel_drift=(tracer_amount() - amount0) / amount0, amount_abs_drift=tracer_amount() - amount0, amount0=amount0, old_density_weighted_rel_drift=(tracer_amount_old() - amount0_old) / amount0_old, wall_s=time.perf_counter() - t0, snapy_file=snapy.__file__, deck=a.deck)
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1); json.dump(rows, open(os.path.join(a.out, "steps.json"), "w"))
torch.save({k: v.detach().cpu().clone() for k, v in state.items() if torch.is_tensor(v)}, os.path.join(a.out, "state_end.pt"))
print("SUMMARY " + json.dumps(summary), flush=True)
