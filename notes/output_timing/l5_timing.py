"""CANOE-109 (Q3): what an output write costs the step loop, lane 5 (BP5, SST) against the float32 NetCDF write of the
same fields in the same run. Straka deck scaled 16x (1024x4096, one block, CUDA, eager), one output block per arm:
  netcdf : type netcdf, float32 (per-block file + combine on this process)
  bp5    : type adios2, engine BP5, float32, synchronous
  sst    : type adios2, engine SST, float32, no reader attached (RendezvousReaderCount 0, QueueLimit 3 Discard)
Every model step calls make_outputs (output cadence <= model dt): 10 warm-up outputs, then 50 timed outputs; each
output call and each model step (RK stages) is bracketed by torch.cuda.synchronize(); medians over the 50.
  python l5_timing.py --arm bp5 --nx1 1024 --nx2 4096 --out /tmp/l5tim/bp5 --json aam/output/l5_timing.json
"""
import argparse, json, os, shutil, statistics, tempfile, time
import yaml, torch
from pathlib import Path
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR

RD = 8.31446261815324 / 29.0e-3; CP = 3.5 * RD

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=("netcdf", "bp5", "sst"))
ap.add_argument("--nx1", type=int, default=1024); ap.add_argument("--nx2", type=int, default=4096)
ap.add_argument("--warm", type=int, default=10); ap.add_argument("--timed", type=int, default=50)
ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

root = Path(os.environ["SNAPY_EXAMPLES"]); cfg = yaml.safe_load((root / "straka.yaml").read_text())
cfg["geometry"]["cells"].update(nx1=a.nx1, nx2=a.nx2); cfg["distribute"]["nb2"] = 1
cfg["basename"] = "c109"; cfg["output_dir"] = a.out
shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out, exist_ok=True)
dt = 0.1 * 64.0 / a.nx1                      # the stock 0.1 s at 64x256, scaled with the cell size
out = {"variables": ["prim"], "dt": dt * 0.5}  # due at every step
if a.arm == "netcdf":
    out.update({"type": "netcdf", "double_precision": False})
else:
    out.update({"type": "adios2", "engine": "BP5" if a.arm == "bp5" else "SST", "precision": "float32"})
cfg["outputs"] = [out]
cfg["integration"].update({"ncycle_out": 0, "execution": "eager", "nlim": -1, "tlim": 1.0e9})
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=a.out) as f:
    yaml.safe_dump(cfg, f)
block = MeshBlock(MeshBlockOptions.from_yaml(f.name)); os.unlink(f.name)
dev = torch.device(a.device); block.to(dev)
z = block.module("coord").buffer("x1v").view(1, 1, -1); x = block.module("coord").buffer("x2v").view(1, -1, 1)
w = block.module("hydro").buffer("D").double().clone().zero_()
temp = 300.0 - 9.8 * z / CP; w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
w[kIDN] = w[kIPR] / (RD * temp)
ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)
state, _ = block.initialize({"hydro_w": w, "scalar_r": ratio})
nst = len(block.intg.stages)

def sync():
    if dev.type == "cuda": torch.cuda.synchronize(dev)

payload = 5 * a.nx1 * a.nx2 * 4   # rho, vel1, vel2, vel3, press as float32
t = 0.0; step_t, out_t = [], []
block.make_outputs(state, t)      # the first write opens the stream/file; not timed
for n in range(a.warm + a.timed):
    sync(); t0 = time.perf_counter()
    for s in range(nst): block.forward(state, dt, s)
    sync(); t1 = time.perf_counter()
    t += dt
    block.make_outputs(state, t)
    sync(); t2 = time.perf_counter()
    if n >= a.warm:
        step_t.append(t1 - t0); out_t.append(t2 - t1)
rec = {"arm": a.arm, "nx1": a.nx1, "nx2": a.nx2, "dt": dt, "stages": nst, "warm": a.warm, "timed": a.timed,
       "step_median_s": statistics.median(step_t), "output_median_s": statistics.median(out_t),
       "step_min_s": min(step_t), "output_min_s": min(out_t), "output_max_s": max(out_t),
       "payload_bytes": payload, "device": dev.type,
       "gpu_mem_max_alloc_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0}
print("C109", json.dumps(rec), flush=True)
rows = json.load(open(a.json)) if os.path.exists(a.json) else []
rows = [r for r in rows if r["arm"] != a.arm] + [rec]
json.dump(rows, open(a.json, "w"), indent=1)
print(f"{a.arm}: step median {rec['step_median_s']*1e3:.2f} ms, output median {rec['output_median_s']*1e3:.2f} ms "
      f"(min {rec['output_min_s']*1e3:.2f}, max {rec['output_max_s']*1e3:.2f}), payload {payload/1e6:.1f} MB", flush=True)
print("TIMING_DONE", flush=True)
