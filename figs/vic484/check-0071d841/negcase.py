"""negcase.py: one step of the test_tracer_shortfall.py setup with a chosen pulse, step, tracer pattern and precision;
on a rejected step halves dt and retries (max 4), as the drivers do.  python negcase.py --device cpu --prec float32 --pulse 300 --dt 3500 --levels 0,5,6,7"""
import argparse, copy, math, os, sys, torch
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--prec", default="float32"); ap.add_argument("--pulse", type=float, default=300.)
ap.add_argument("--dt", type=float, default=3500.); ap.add_argument("--levels", default="0,5,6,7"); ap.add_argument("--tests", required=True); ap.add_argument("--retries", type=int, default=4)
a = ap.parse_args(); sys.path.insert(0, a.tests); os.chdir(a.tests)
import test_pert_sphere as T
from snapy import kIDN, kIPR
cfg0 = T.deck(**{"dynamics/precision": a.prec, "integration/implicit-scheme": 9, "integration/implicit-precision": "auto", "integration/cfl": 1.2})
cfg = copy.deepcopy(cfg0); cfg["scalar"] = {"nvar": 2, "names": ["tracer", "uniform"], "reconstruct": {"type": "weno5", "shock": False}}
mesh = T.build(cfg, a.device); T.DECKS[id(mesh)] = (cfg0, a.device); ng = T.NG; state = []
hi = {int(x) for x in a.levels.split(",")}
for bi, (block, (cells, _)) in enumerate(zip(mesh.blocks, T.column_of(cfg0, a.device))):
    cells = cells.double(); w = T.buf(block, "hydro.D").double().clone().zero_(); w[kIDN] = cells[0].view(1, 1, -1); w[kIPR] = cells[1].view(1, 1, -1)
    if bi == 1: w[kIPR, ng + 0, ng + 2, ng + 4] += a.pulse
    lev = torch.arange(w.size(-1), device=w.device) - ng
    r = torch.tensor([1.001 if int(l) in hi else 0.001 for l in lev], dtype=torch.float64, device=w.device)
    r = torch.stack([r, torch.full_like(r, 0.5)])
    state.append({"hydro_w": w, "scalar_r": r.view(2, 1, 1, -1).expand(2, w.size(1), w.size(2), w.size(3)).clone()})
state, _ = mesh.initialize(state); mesh.set_cycle(1); I = (slice(ng, -ng),) * 3
dt = a.dt
for attempt in range(a.retries + 1):
    for stage in range(len(mesh.blocks[0].module("intg").stages)): mesh.forward(state, dt, stage)
    m = [float(s["scalar_r"][0][I].min()) for s in state]; p = min(range(len(m)), key=lambda i: m[i]); arr = state[p]["scalar_r"][0][I]
    loc = [int(x) for x in torch.unravel_index(arr.argmin(), arr.shape)]
    redo = int(mesh.check_redo(state))
    print(f"RESULT {a.device} {a.prec} pulse {a.pulse:g} dt {dt:g} attempt {attempt}: lowest scalar_r {m[p]:+.5e} block {p} (k,j,level) {loc}; cells below 0: {sum(int((s['scalar_r'][0][I] < 0).sum()) for s in state)}; redo {redo}", flush=True)
    if redo == 0: break
    dt *= 0.5
