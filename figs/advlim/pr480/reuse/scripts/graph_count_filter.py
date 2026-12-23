#!/usr/bin/env python3
"""#480: CUDA stage-graph capture count on the rest test's band mesh (48 x 48 x 26 stratified column), filter on (cfl 1.5) or off,
implicit-scheme 9, execution graph; prints MeshBlock.execution_report() per step. For the reuse-commit check (one capture per stage).
  python graph_count_filter.py --snapy <tree> --filter on --steps 20 --device cuda --out x.json"""
import argparse, os, sys, json, tempfile, time
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True); ap.add_argument("--filter", choices=["on", "off"], default="on"); ap.add_argument("--cfl", type=float, default=None)
ap.add_argument("--n", type=int, default=48); ap.add_argument("--steps", type=int, default=20); ap.add_argument("--device", default="cuda")
ap.add_argument("--execution", default="cuda-graph"); ap.add_argument("--out")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.snapy, "tests"))
import torch, yaml
import test_acoustic_filter_rest as T
os.environ.update(DEVICE=a.device, DEVICE_ID="0")
orig = T.MeshOptions; FLAG = a.filter == "on"; CFL = a.cfl if a.cfl is not None else (1.5 if FLAG else 0.5)
class MO:
    @staticmethod
    def from_yaml(path):
        cfg = yaml.safe_load(open(path)); cfg["dynamics"]["acoustic-filter"] = FLAG; cfg["integration"]["cfl"] = CFL; cfg["integration"]["execution"] = a.execution
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(cfg, f); p = f.name
        try: return orig.from_yaml(p)
        finally: os.unlink(p)
T.MeshOptions = MO
mesh = T.make_mesh(a.n, a.device); block = mesh.blocks[0]
z = block.module("coord").buffer("x1v").double().cpu()
inner = [torch.tensor([float(x) for x in c.split()]) for c in (T.P, T.RHO)]
p, rho = (torch.nn.functional.pad(c.double(), (3, 3)) for c in inner)
for c in (p, rho): c[:3], c[-3:] = c[3], c[-4]
w = torch.zeros(block.module("hydro").buffer("D").shape, dtype=torch.float64)
gen = torch.Generator().manual_seed(0); dT = T.NOISE * torch.randn(w[T.kIDN].shape, generator=gen, dtype=torch.float64)
w[T.kIPR] = p; w[T.kIDN] = rho * (1.0 - dT * rho * T.RD / p)
states, _ = mesh.initialize([{"hydro_w": w.to(a.device)}])
def report():
    try: return dict(block.execution_report())
    except Exception as e: return {"error": str(e)[:120]}
cap = None
try: cap = block.execution_capability(states[0])
except Exception as e: cap = {"error": str(e)[:200]}
per = []; t0 = None; redo = 0
for step in range(1, a.steps + 1):
    if step == 6: torch.cuda.synchronize() if a.device == "cuda" else None; t0 = time.time()
    dt = mesh.max_time_step(states); mesh.set_cycle(step)
    for stage in range(3): mesh.forward(states, dt, stage)
    redo += int(mesh.check_redo(states) != 0); per.append(report())
if a.device == "cuda": torch.cuda.synchronize()
ms = (time.time() - t0) / max(1, a.steps - 5) * 1e3
rep = {"filter": a.filter, "cfl": CFL, "execution": a.execution, "n": a.n, "steps": a.steps, "redo": redo, "per_step": per, "report_end": per[-1], "ms_per_step_after_warmup": ms, "capability": cap}
if a.out: json.dump(rep, open(a.out, "w"), indent=1)
print("CAPABILITY", json.dumps(cap, default=str)[:1500])
e = per[-1]; print(f"FILTERGRAPH filter={a.filter} cfl={CFL} exec={a.execution} steps={a.steps} redo={redo} captures {e.get('captures')} replays {e.get('replays')} eager {e.get('eager')} graphs {e.get('graphs')} host {e.get('host')} ms/step {ms:.2f}")
