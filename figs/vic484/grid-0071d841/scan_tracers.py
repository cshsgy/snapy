"""scan_tracers.py: my grid of one-step tracer runs on the test_tracer_shortfall.py setup (not Jiheng's 340-run scan):
pulses 5..400 Pa (+) x steps 300..5215 s x four tracer patterns x FP32/FP64; one line per run with accept/reject and the lowest scalar_r.
python scan_tracers.py --device cpu --tests <snapy tests dir> [--out file]"""
import argparse, copy, math, os, sys, time, torch
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--tests", required=True); ap.add_argument("--out", default=None)
ap.add_argument("--pulses", default="5,10,20,50,100,150,200,300,400"); ap.add_argument("--steps", default="300,1000,2000,3500,5215"); ap.add_argument("--precs", default="float32,float64")
a = ap.parse_args(); sys.path.insert(0, a.tests); os.chdir(a.tests)
import test_pert_sphere as T
from snapy import kIDN, kIPR
PAT = {"upper_half": lambda lev, nx1: lev >= nx1 // 2, "alternating": lambda lev, nx1: lev % 2 == 0,
       "pairs": lambda lev, nx1: (lev % 4 == 2) | (lev % 4 == 3), "low_inflow": lambda lev, nx1: (lev == 0) | (lev >= 5)}
out = open(a.out, "a") if a.out else sys.stdout
torch.set_num_threads(4)
def run(prec, pat, pulse, dt):
    cfg0 = T.deck(**{"dynamics/precision": prec, "integration/implicit-scheme": 9, "integration/implicit-precision": "auto", "integration/cfl": 1.2})
    cfg = copy.deepcopy(cfg0); cfg["scalar"] = {"nvar": 2, "names": ["tracer", "uniform"], "reconstruct": {"type": "weno5", "shock": False}}
    mesh = T.build(cfg, a.device); T.DECKS[id(mesh)] = (cfg0, a.device); ng, nx1 = T.NG, cfg["geometry"]["cells"]["nx1"]; state = []
    for bi, (block, (cells, _)) in enumerate(zip(mesh.blocks, T.column_of(cfg0, a.device))):
        cells = cells.double(); w = T.buf(block, "hydro.D").double().clone().zero_(); w[kIDN] = cells[0].view(1, 1, -1); w[kIPR] = cells[1].view(1, 1, -1)
        if bi == 1: w[kIPR, ng + 0, ng + 2, ng + 4] += pulse
        lev = torch.arange(w.size(-1), device=w.device) - ng
        r = torch.where(PAT[pat](lev, nx1), 1.001, 0.001); r = torch.stack([r.double(), torch.full_like(r, 0.5, dtype=torch.float64)])
        state.append({"hydro_w": w, "scalar_r": r.view(2, 1, 1, -1).expand(2, w.size(1), w.size(2), w.size(3)).clone()})
    state, _ = mesh.initialize(state); mesh.set_cycle(1); I = (slice(ng, -ng),) * 3
    for stage in range(len(mesh.blocks[0].module("intg").stages)): mesh.forward(state, dt, stage)
    end_min = min(float(s["scalar_r"][0][I].min()) for s in state); u_dev = max(float((s["scalar_r"][1][I] / 0.5 - 1.0).abs().max()) for s in state)
    redo = int(mesh.check_redo(state))
    return redo, end_min, u_dev
t0 = time.time(); n = acc = rej = 0; lowest_acc = math.inf
for prec in a.precs.split(","):
    for pat in PAT:
        for pulse in [float(x) for x in a.pulses.split(",")]:
            for dt in [float(x) for x in a.steps.split(",")]:
                redo, end_min, u_dev = run(prec, pat, pulse, dt); n += 1
                if redo == 0: acc += 1; lowest_acc = min(lowest_acc, end_min)
                else: rej += 1
                print(f"SCAN {a.device} {prec} {pat:11s} pulse {pulse:5g} dt {dt:5g}: {'accepted' if redo == 0 else 'REJECTED'} end min scalar_r {end_min:+.5e} uniform dev {u_dev:.2e}", file=out, flush=True)
print(f"SCAN_SUMMARY {a.device}: {n} runs, {acc} accepted, {rej} rejected, lowest end scalar_r over accepted runs {lowest_acc:+.5e}, {time.time() - t0:.0f} s", file=out, flush=True)
