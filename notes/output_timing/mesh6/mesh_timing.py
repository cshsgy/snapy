"""Xi's Mesh timing for #452: shallow_splash_mesh6 (six panels, six blocks on six worker streams, one process) with an
adios2 BP5 output every cycle (default statistics, float32), per-cycle wall time (step + output) on the L40S.
  python mesh_timing.py --deck mesh6_bp5.yaml --warm 10 --timed 50 --out /tmp/mt/<tag> --json <file> --tag <variant>
The variant is selected by PYTHONPATH (pkg_sst = event path, pkg_sst_sync = the merged sink's synchronize)."""
import argparse, json, os, shutil, statistics, time, math
import torch, yaml
from snapy import Mesh, MeshOptions, kIDN
import snapy

ap = argparse.ArgumentParser()
ap.add_argument("--deck", required=True); ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
ap.add_argument("--tag", required=True); ap.add_argument("--warm", type=int, default=10); ap.add_argument("--timed", type=int, default=50)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.deck))
cfg["output_dir"] = a.out
shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out, exist_ok=True)
deck = os.path.join(a.out, "deck.yaml"); yaml.safe_dump(cfg, open(deck, "w"))
dev = torch.device("cuda", 0)
mesh = Mesh(MeshOptions.from_yaml(deck))
blocks = list(mesh.blocks)
for b in blocks: b.to(dev)
FACES = ["+X", "+Y", "-X", "+Z", "-Y", "-Z"]  # CS_FACE_NAMES, src/layout/cubed_sphere_layout.cpp
phi, dphi, radius = (float(cfg["problem"][k]) for k in ("phi", "dphi", "radius"))  # the deck writes 5.E5, a string to YAML
vars = []
for b in blocks:
    lay = b.get_layout(); rx, ry, face_id = lay.loc_of(lay.options.rank()) if hasattr(lay, "options") else lay.loc_of(0)
    co = b.module("coord")
    x1v, x2v, x3v = co.buffer("x1v"), co.buffer("x2v"), co.buffer("x3v")
    beta, alpha, r = torch.meshgrid(x3v, x2v, x1v, indexing="ij")
    lon, lat = snapy.coord.cs_ab_to_lonlat(FACES[face_id], alpha, beta)
    nvar = b.module("hydro").module("eos").nvar() if hasattr(b.module("hydro").module("eos"), "nvar") else 3
    w = torch.zeros((nvar, x3v.numel(), x2v.numel(), x1v.numel()), dtype=torch.float64, device=dev)
    dist = (math.pi / 2 - lat) * r
    anomaly = (dist < radius) & (lat > math.pi / 4)
    w[kIDN] = torch.where(anomaly, torch.full_like(r, phi + dphi), torch.full_like(r, phi))
    vars.append({"hydro_w": w})
vars, t = mesh.initialize(vars)
nst = len(blocks[0].intg.stages) if hasattr(blocks[0], "intg") else 3
mesh.make_outputs(vars, t)
cycle = 0
times = []
for n in range(a.warm + a.timed):
    torch.cuda.synchronize(dev); t0 = time.perf_counter()
    dt = mesh.max_time_step(vars)
    for s in range(nst): mesh.forward(vars, dt, s)
    cycle += 1; mesh.set_cycle(cycle); t += dt
    mesh.make_outputs(vars, t)
    torch.cuda.synchronize(dev); t1 = time.perf_counter()
    if n >= a.warm: times.append(t1 - t0)
q = statistics.quantiles(times, n=4)
rec = {"tag": a.tag, "cycles": a.timed, "warm": a.warm, "median_s": statistics.median(times), "q1_s": q[0], "q3_s": q[2],
       "min_s": min(times), "max_s": max(times), "dt": dt, "times_s": times}
rows = json.load(open(a.json)) if os.path.exists(a.json) else []
rows.append(rec); json.dump(rows, open(a.json, "w"), indent=1)
print(f"{a.tag}: per-cycle median {rec['median_s']*1e3:.2f} ms (q1 {rec['q1_s']*1e3:.2f}, q3 {rec['q3_s']*1e3:.2f}, min {rec['min_s']*1e3:.2f}, max {rec['max_s']*1e3:.2f}), {a.timed} cycles", flush=True)
print("MT_DONE", flush=True)
