"""scan_causes.py (Xi 1798157000): the 150/200/300/400 Pa x 5215 s runs of my grid, four patterns, FP32/FP64, with the lowest dry density and the lowest
tracer ratio read at the end of the first attempt BEFORE check_redo (a rejection restores the state), plus accept/reject.
python scan_causes.py --device cuda --tests DIR --out FILE"""
import argparse, copy, os, sys, torch
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--tests", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--pulses", default="150,200,300,400"); ap.add_argument("--dt", type=float, default=5215.0); a = ap.parse_args(); sys.path.insert(0, a.tests); os.chdir(a.tests)
import test_pert_sphere as T
from snapy import kIDN, kIPR
PAT = {"upper_half": lambda lev, nx1: lev >= nx1 // 2, "alternating": lambda lev, nx1: lev % 2 == 0, "pairs": lambda lev, nx1: (lev % 4 == 2) | (lev % 4 == 3), "low_inflow": lambda lev, nx1: (lev == 0) | (lev >= 5)}
out = open(a.out, "a")
for prec in ("float32", "float64"):
    for pat, fn in PAT.items():
        for pulse in [float(x) for x in a.pulses.split(",")]:
            cfg0 = T.deck(**{"dynamics/precision": prec, "integration/implicit-scheme": 9, "integration/implicit-precision": "auto", "integration/cfl": 1.2})
            cfg = copy.deepcopy(cfg0); cfg["scalar"] = {"nvar": 2, "names": ["tracer", "uniform"], "reconstruct": {"type": "weno5", "shock": False}}
            mesh = T.build(cfg, a.device); T.DECKS[id(mesh)] = (cfg0, a.device); ng, nx1 = T.NG, cfg["geometry"]["cells"]["nx1"]; state = []
            for bi, (block, (cells, _)) in enumerate(zip(mesh.blocks, T.column_of(cfg0, a.device))):
                cells = cells.double(); w = T.buf(block, "hydro.D").double().clone().zero_(); w[kIDN] = cells[0].view(1, 1, -1); w[kIPR] = cells[1].view(1, 1, -1)
                if bi == 1: w[kIPR, ng + 0, ng + 2, ng + 4] += pulse
                lev = torch.arange(w.size(-1), device=w.device) - ng; r = torch.where(fn(lev, nx1), 1.001, 0.001)
                r = torch.stack([r.double(), torch.full_like(r, 0.5, dtype=torch.float64)]); state.append({"hydro_w": w, "scalar_r": r.view(2, 1, 1, -1).expand(2, w.size(1), w.size(2), w.size(3)).clone()})
            state, _ = mesh.initialize(state); mesh.set_cycle(1); I = (slice(ng, -ng),) * 3
            rho0 = min(float(s["hydro_w"][kIDN][I].min()) for s in state); p0 = min(float(s["hydro_w"][kIPR][I].min()) for s in state)
            for stage in range(3): mesh.forward(state, a.dt, stage)
            # the end state of the attempt, converted the way check_redo does, before its decision
            for block, s in zip(mesh.blocks, state): s["hydro_w"].copy_(block.module("hydro.eos").compute("U'->W", (s["hydro_u"],)))
            rho_end = min(float(s["hydro_w"][kIDN][I].min()) for s in state); p_end = min(float(s["hydro_w"][kIPR][I].min()) for s in state)
            r_end = min(float(s["scalar_r"][0][I].min()) for s in state)
            redo = int(mesh.check_redo(state))
            line = f"CAUSE {a.device} {prec} {pat:11s} pulse {pulse:5g} dt {a.dt:g}: {'accepted' if redo == 0 else 'REJECTED'} lowest dry density {rho_end:.6e} (start {rho0:.6e}) lowest pressure {p_end:.6e} (start {p0:.6e}) lowest tracer {r_end:+.5e}"
            print(line, file=out, flush=True); print(line, flush=True)
