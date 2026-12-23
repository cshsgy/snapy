"""Where the filtered step's time goes: 5 warm-up steps, then N profiled steps (torch.profiler, CUDA) on the JW06 C48 deck
with the acoustic filter at cfl 1.5. argv: out_dir [nsteps]. Package via PYTHONPATH."""
import sys, os, json, time, argparse
from pathlib import Path
sys.path.insert(0, os.environ["WS"] + "/aam/jw06trial")
import torch
import run_jw06_trial as drv
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
args = argparse.Namespace(resolution=48, levels=26, subdivide=1, device="cuda", balanced=False, plain_dynamics=False,
                          dynamics=None, integration=None, stages=3, restart=os.environ["WS"] + "/aam/jw06earth/run_s9/state_d09.pt",
                          days=1.0, max_steps=10**9, max_retries=400, dump_hours=1000.0, flush_every=20, wall_cap=3600.0, out=str(out))
mesh, states, coords, bottom, t0, cycle0 = drv.make(args, {"acoustic-filter": True}, {"implicit-scheme": 9, "cfl": 1.5})
nst = 3
def step():
    dt = mesh.max_time_step(states)
    for s in range(nst): mesh.forward(states, dt, s)
    assert mesh.check_redo(states) == 0
for _ in range(5): step()
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(N): step()
torch.cuda.synchronize(); plain = (time.perf_counter() - t) / N
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(N): step()
    torch.cuda.synchronize()
ka = prof.key_averages()
tot_cuda = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in ka) / 1e6 / N
rows = sorted(ka, key=lambda e: -getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)))
top = [(e.key[:90], getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1e6 / N, e.count // N) for e in rows[:40]]
res = {"pkg": os.environ.get("PYTHONPATH", "").split(":")[0], "steps": N, "plain_s_per_step": plain, "cuda_kernel_s_per_step": tot_cuda, "top": top}
json.dump(res, open(out / "prof.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "top"}))
for k, s, c in top: print(f"{s*1e3:9.2f} ms  x{c:4d}  {k}")
