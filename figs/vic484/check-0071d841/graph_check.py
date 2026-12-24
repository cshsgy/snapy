"""graph_check.py (Xi item 3): the shortfall decisions under integration.execution cuda-graph vs eager, three consecutive steps with the
tracer rescaled between steps (x1000, x0.001, Linfeng's probe), from the test_tracer_shortfall.py setup. Prints redo per step and mode.
python graph_check.py --tests DIR --case low_inflow|negative_start|negative_start_rejected"""
import argparse, copy, os, sys, torch
ap = argparse.ArgumentParser(); ap.add_argument("--tests", required=True); ap.add_argument("--case", default="low_inflow"); a = ap.parse_args()
sys.path.insert(0, a.tests); os.chdir(a.tests)
import test_pert_sphere as T
import test_tracer_shortfall as S
from snapy import kIDN, kIPR
def run(execution):
    pulse, dt, high = S.CASES[a.case]; prec = "float64" if a.case.startswith("negative") else "float32"
    cfg0 = T.deck(**{"dynamics/precision": prec, "integration/implicit-scheme": 9, "integration/implicit-precision": "auto", "integration/cfl": 1.2, "integration/execution": execution})
    cfg = copy.deepcopy(cfg0); cfg["scalar"] = {"nvar": 2, "names": ["tracer", "uniform"], "reconstruct": {"type": "weno5", "shock": False}}
    mesh = T.build(cfg, "cuda"); T.DECKS[id(mesh)] = (cfg0, "cuda"); ng, nx1 = T.NG, cfg["geometry"]["cells"]["nx1"]; state = []
    for bi, (block, (cells, _)) in enumerate(zip(mesh.blocks, T.column_of(cfg0, "cuda"))):
        cells = cells.double(); w = T.buf(block, "hydro.D").double().clone().zero_(); w[kIDN] = cells[0].view(1, 1, -1); w[kIPR] = cells[1].view(1, 1, -1)
        if bi == 1:
            for level, amount in ((4, pulse),) if isinstance(pulse, float) else pulse: w[kIPR, ng + 0, ng + 2, ng + level] += amount
        lev = torch.arange(w.size(-1), device=w.device) - ng
        r = torch.ones_like(lev, dtype=torch.float64) if high == "ones" else torch.where((S.CASES["low_inflow"][2] if high == "low_inflow_neg" else high)(lev, nx1), 1.001, 0.001)
        r = torch.stack([r.double(), torch.full_like(r, 0.5, dtype=torch.float64)]).view(2, 1, 1, -1).expand(2, w.size(1), w.size(2), w.size(3)).clone()
        if high in ("ones", "low_inflow_neg") and bi == 1: r[0, ng + 0, ng + 2, ng + 3] = -0.02
        state.append({"hydro_w": w, "scalar_r": r})
    state, _ = mesh.initialize(state); I = (slice(ng, -ng),) * 3; out = []
    for step, scale in enumerate((1.0, 1000.0, 0.001)):
        if scale != 1.0:
            for s in state: s["scalar_r"][0].mul_(scale); s["scalar_s"][0].mul_(scale)
        mesh.set_cycle(step + 1); d = dt
        for attempt in range(3):  # a rejected attempt is retried at half the step, as the drivers do
            for stage in range(3): mesh.forward(state, d, stage)
            low = min(float(s["scalar_r"][0][I].min()) for s in state); redo = int(mesh.check_redo(state))
            out.append((step + 1, attempt, scale, d, low, redo)); print(f"{execution:10s} step {step + 1} attempt {attempt} scale {scale:g} dt {d:g}: lowest {low:+.5e} redo {redo}", flush=True)
            if redo == 0: break
            d *= 0.5
    return out
e = run("eager"); g = run("cuda-graph")
same = len(e) == len(g) and all(a[:4] == b[:4] and a[5] == b[5] for a, b in zip(e, g)); print("DECISIONS", "MATCH" if same else "DIFFER", [(x[0], x[1], x[5]) for x in e], [(x[0], x[1], x[5]) for x in g])
