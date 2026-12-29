"""CANOE-109 (Q3), "same run" form: NetCDF float32 and BP5 float32 (and optionally SST) as output streams of ONE run,
each stream's write timed separately on the step thread. Straka deck scaled 16x (1024x4096, one block, CUDA, eager).
Every model step writes every stream (output cadence <= model dt): 10 warm-up steps, then 50 timed; each stream's
write and each model step (RK stages) is bracketed by torch.cuda.synchronize(); medians over the 50.

The writes are issued per stream through OutputType.write_output_file (the binding on the GriddedWriter class), with
the schedule advanced by hand exactly as MeshBlockImpl::make_outputs does (next_time += dt, file_number += 1), so the
files and stream steps are the same as a make_outputs run; only the timer sits between the streams.
  python l5_timing2.py --arms netcdf,bp5 --nx1 1024 --nx2 4096 --out /tmp/l5tim2/nb --json aam/output/l5_timing2.json
"""
import argparse, json, os, shutil, statistics, tempfile, time
import yaml, torch
from pathlib import Path
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR

RD = 8.31446261815324 / 29.0e-3; CP = 3.5 * RD
ARMS = ("netcdf", "bp5", "sst")

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="netcdf,bp5", help="comma list in stream order, from netcdf,bp5,sst")
ap.add_argument("--nx1", type=int, default=1024); ap.add_argument("--nx2", type=int, default=4096)
ap.add_argument("--warm", type=int, default=10); ap.add_argument("--timed", type=int, default=50)
ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--build-commit", default="", help="full sha of the snapy build that produced the package")
ap.add_argument("--variant", default="", help="copy variant of the ADIOS2 sink in that build, e.g. device-synchronize")
a = ap.parse_args()
arms = [s.strip() for s in a.arms.split(",") if s.strip()]
assert arms and all(s in ARMS for s in arms) and len(set(arms)) == len(arms), arms

root = Path(os.environ["SNAPY_EXAMPLES"]); cfg = yaml.safe_load((root / "straka.yaml").read_text())
cfg["geometry"]["cells"].update(nx1=a.nx1, nx2=a.nx2); cfg["distribute"]["nb2"] = 1
cfg["basename"] = "c109"; cfg["output_dir"] = a.out
shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out, exist_ok=True)
dt = 0.1 * 64.0 / a.nx1                      # the stock 0.1 s at 64x256, scaled with the cell size
dt_out = dt * 0.5                            # due at every step
outs = []
for arm in arms:
    o = {"variables": ["prim"], "dt": dt_out}
    if arm == "netcdf":
        o.update({"type": "netcdf", "double_precision": False})
    else:
        o.update({"type": "adios2", "engine": "BP5" if arm == "bp5" else "SST", "precision": "float32"})
    outs.append(o)
cfg["outputs"] = outs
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

streams = list(block.cpp_module.get_outputs())
assert len(streams) == len(arms), (len(streams), arms)
for s in streams:
    assert hasattr(s, "write_output_file"), type(s)

def sync():
    if dev.type == "cuda": torch.cuda.synchronize(dev)

def write_all(t, timers=None):
    """what make_outputs does for streams that are due at t, one stream at a time, timed per stream"""
    for arm, s in zip(arms, streams):
        assert t >= s.next_time, (arm, t, s.next_time)
        sync(); t0 = time.perf_counter()
        s.write_output_file(block, state, t, 0)
        sync(); t1 = time.perf_counter()
        s.next_time += dt_out; s.file_number += 1
        if timers is not None: timers[arm].append(t1 - t0)

payload = 5 * a.nx1 * a.nx2 * 4   # rho, vel1, vel2, vel3, press as float32
t = 0.0; step_t = []; out_t = {arm: [] for arm in arms}
write_all(t)                       # the first write opens the stream/file; not timed
for n in range(a.warm + a.timed):
    sync(); t0 = time.perf_counter()
    for s in range(nst): block.forward(state, dt, s)
    sync(); t1 = time.perf_counter()
    t += dt
    write_all(t, out_t if n >= a.warm else None)
    if n >= a.warm: step_t.append(t1 - t0)

rec = {"run": "+".join(arms), "arms": arms, "nx1": a.nx1, "nx2": a.nx2, "dt": dt, "stages": nst,
       "warm": a.warm, "timed": a.timed, "step_median_s": statistics.median(step_t), "step_min_s": min(step_t),
       "payload_bytes": payload, "device": dev.type,
       "gpu_mem_max_alloc_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0,
       "build_commit": a.build_commit, "copy_variant": a.variant,
       # the sinks' own buffering (BP5 deferred Put flushed at EndStep, NetCDF through HDF5, no fsync); the driver
       # changes no buffering parameter
       "buffered_writes": True,
       "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else ""}
for arm in arms:
    v = out_t[arm]
    rec[arm] = {"output_median_s": statistics.median(v), "output_min_s": min(v), "output_max_s": max(v)}
if "netcdf" in arms:
    nc = rec["netcdf"]["output_median_s"]
    for arm in arms:
        if arm != "netcdf": rec[arm]["ratio_to_netcdf_median"] = rec[arm]["output_median_s"] / nc
print("C109", json.dumps(rec), flush=True)
rows = json.load(open(a.json)) if os.path.exists(a.json) else []
rows = [r for r in rows if r.get("run") != rec["run"]] + [rec]
json.dump(rows, open(a.json, "w"), indent=1)
line = f"{rec['run']}: step median {rec['step_median_s']*1e3:.2f} ms; " + "; ".join(
    f"{arm} write median {rec[arm]['output_median_s']*1e3:.2f} ms (min {rec[arm]['output_min_s']*1e3:.2f}, max "
    f"{rec[arm]['output_max_s']*1e3:.2f})" + (f" = {rec[arm]['ratio_to_netcdf_median']:.2f}x netcdf"
                                             if "ratio_to_netcdf_median" in rec[arm] else "") for arm in arms)
print(line + f"; payload {payload/1e6:.1f} MB per stream", flush=True)
print("TIMING_DONE", flush=True)
