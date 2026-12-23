"""Resting-column box runs (Xi 1797989376).  Deck box.yaml; state = the A13 day-9 area-weighted
mean column (a13_day9_column.json: p, rho per level, interpolated in height) at rest, plus FP64
white noise: --noise-T K in temperature at fixed pressure (rho adjusted; --noise-mode T_fixed_rho
applies it to p instead) and optionally --noise-w m/s in the vertical velocity, fixed seed so all
runs start from the same field.  Cases: --dynamics / --integration JSON overrides as in
run_jw06_trial.py; --column <json> picks the start column; --force-dt <s> takes every step at that value instead of the CFL bound (case 3:
deck cfl 1.5 with the filter, step of the cfl 0.5 run).  Primitive dumps every --dump-every steps (prim_sNNNNN.npz:
rho, press, vel1, vel2, vel3 on the interior, plus T), steps.csv, summary.json."""
import argparse, json, math, os, sys, tempfile, time
from pathlib import Path
import numpy as np, torch, yaml
HERE = Path(__file__).resolve().parent
RD = 287.0

def make(args, dyn_over, intg_over):
    import snapy
    device = torch.device(args.device); os.environ.update(DEVICE=device.type, DEVICE_ID="0")
    cfg = yaml.safe_load((HERE / "box.yaml").read_text())
    cfg["dynamics"].update(dyn_over); cfg["integration"].update(intg_over)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); (out / "deck_effective.yaml").write_text(yaml.safe_dump(cfg))
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as deck:
        yaml.safe_dump(cfg, deck); deck.flush()
        opts = snapy.MeshOptions.from_yaml(deck.name); mesh = snapy.Mesh(opts)
    col = json.load(open(args.column)); zc = np.array(col["z_m"]); pc = np.array(col["p"]); rc = np.array(col["rho"])
    if len(mesh.blocks) != 1: raise RuntimeError(f"expected one block, got {len(mesh.blocks)}")
    block = mesh.blocks[0]; block.to(device); coord = block.module("coord")
    x1v = coord.buffer("x1v").double().cpu().numpy()
    # log-linear in p and rho between levels, clamped beyond the ends (ghosts are refilled by the reflecting boundary)
    p = np.exp(np.interp(x1v, zc, np.log(pc))); rho = np.exp(np.interp(x1v, zc, np.log(rc)))
    w = torch.zeros_like(dict(block.named_buffers())["hydro.D"], dtype=torch.float64)
    p_t = torch.tensor(p, dtype=torch.float64, device=device); rho_t = torch.tensor(rho, dtype=torch.float64, device=device)
    w[snapy.kIDN] = rho_t; w[snapy.kIPR] = p_t
    gen = torch.Generator(device="cpu").manual_seed(args.seed); shape = w[snapy.kIDN].shape
    Tn = torch.randn(shape, generator=gen, dtype=torch.float64).to(device) * args.noise_T
    wn = torch.randn(shape, generator=gen, dtype=torch.float64).to(device) * args.noise_w
    if args.noise_mode == "T_fixed_rho":
        w[snapy.kIPR] = w[snapy.kIPR] + w[snapy.kIDN] * RD * Tn     # T' at fixed rho (p changes)
    else:
        T0 = w[snapy.kIPR] / (w[snapy.kIDN] * RD)                   # T' at fixed p (Jiheng 1797991010): rho' = -rho T'/T
        w[snapy.kIDN] = w[snapy.kIDN] * (1.0 - Tn / T0)
    w[snapy.kIV1] = wn
    states = [{"hydro_w": w}]
    states, _ = mesh.initialize(states)
    coords = dict(x1v=x1v, x1f=coord.buffer("x1f").double().cpu().numpy(), x2v=coord.buffer("x2v").double().cpu().numpy(), x3v=coord.buffer("x3v").double().cpu().numpy())
    return mesh, states, coords

def prim(block, state):
    key = "U'->W" if block.anomaly() else "U->W"
    output = torch.empty_like(state["hydro_w"])
    return block.module("hydro.eos").compute(key, [state["hydro_u"].clone(), output])

def run(args):
    import snapy
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dyn_over = json.loads(args.dynamics) if args.dynamics else {}; intg_over = json.loads(args.integration) if args.integration else {}
    mesh, states, coords = make(args, dyn_over, intg_over); np.savez(out / "coords.npz", **coords)
    g = 3; block = mesh.blocks[0]; dt0 = mesh.max_time_step(states)
    cycle = 0; retries = 0; elapsed = 0.0; log = open(out / "steps.csv", "w"); log.write("cycle,t,dt,dt_bound,retries,wall\n")
    print(json.dumps(dict(dt0=dt0, force_dt=args.force_dt, dynamics=dyn_over, integration=intg_over, noise_w=args.noise_w, noise_T=args.noise_T, noise_mode=args.noise_mode, seed=args.seed, device=args.device)), flush=True)
    def dump(tag):
        w = prim(block, states[0])[:, g:-g, g:-g, g:-g].cpu().numpy()
        np.savez(out / f"prim_{tag}.npz", t=elapsed, cycle=cycle, retries=retries, rho=w[snapy.kIDN], press=w[snapy.kIPR], vel1=w[snapy.kIV1], vel2=w[snapy.kIV2], vel3=w[snapy.kIV3], T=w[snapy.kIPR] / (w[snapy.kIDN] * RD))
    start = time.perf_counter(); steps = 0
    while steps < args.max_steps and elapsed < args.days * 86400 - 1e-6:
        if steps % args.dump_every == 0: dump(f"s{steps:05d}")
        bound = mesh.max_time_step(states); step = args.force_dt if args.force_dt else bound
        if not math.isfinite(step) or step <= 0: raise RuntimeError(f"invalid timestep {step}")
        if args.force_dt and args.force_dt > bound * 1.0001: raise RuntimeError(f"forced step {args.force_dt} exceeds the bound {bound}")
        mesh.set_cycle(cycle + 1)
        for stage in range(3): mesh.forward(states, step, stage)
        if mesh.check_redo(states):
            retries += 1; print(f"REDO cycle={cycle + 1} t={elapsed:.1f} dt={step:.3f} retries={retries}", flush=True)
            if retries > args.max_retries: print("ABORT", flush=True); break
            continue
        cycle += 1; steps += 1; elapsed += step; wall = time.perf_counter() - start
        log.write(f"{cycle},{elapsed:.3f},{step:.6f},{bound:.6f},{retries},{wall:.2f}\n")
        if steps % args.flush_every == 0:
            log.flush(); w = prim(block, states[0])[:, g:-g, g:-g, g:-g]
            print(f"STEP {cycle} t={elapsed:.1f} dt={step:.3f} bound={bound:.3f} retries={retries} wall={wall:.1f} max|w|={w[snapy.kIV1].abs().max().item():.3e}", flush=True)
    log.flush(); dump(f"s{steps:05d}_final")
    if args.device == "cuda": torch.cuda.synchronize()
    wall = time.perf_counter() - start
    summary = dict(steps=steps, t_end=elapsed, model_days=elapsed / 86400, wall_seconds=wall, retries=retries, dt0=dt0, force_dt=args.force_dt)
    (out / "summary.json").write_text(json.dumps(summary, indent=1)); print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True); ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--dynamics"); ap.add_argument("--integration"); ap.add_argument("--force-dt", type=float)
    ap.add_argument("--noise-w", type=float, default=0.0); ap.add_argument("--noise-T", type=float, default=1e-7); ap.add_argument("--noise-mode", choices=("T_fixed_p", "T_fixed_rho"), default="T_fixed_p"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=float, default=100.0); ap.add_argument("--max-steps", type=int, default=10**9); ap.add_argument("--max-retries", type=int, default=50)
    ap.add_argument("--dump-every", type=int, default=12); ap.add_argument("--column", default=str(HERE / "a13_day9_column_lin.json")); ap.add_argument("--flush-every", type=int, default=20)
    run(ap.parse_args())
