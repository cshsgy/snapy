"""COPY of aam/jw06trial/run_jw06_trial.py with one NVTX range per RK stage (step<n>/stage<k>) for nsys; nothing else changed.

JW06 Earth acoustic trial driver (Xi, ROUND-2 1797929757).

Same deck construction as aam/jw06earth/run_jw06.py (examples/jw06.py as shipped), plus:
  --restart   load hydro_w of every block from a saved state (state_dNN.pt of run_jw06.py)
              before mesh.initialize, and continue the clock from its t / cycle;
  --dynamics  JSON overrides of the dynamics block (e.g. {"acoustic-filter": true});
  --integration JSON overrides of the integration block (cfl, type, multirate, ...);
  --stages    number of RK stages per step (3 for rk3, 4 for rk3s4);
  retries:    a rejected step (mesh.check_redo) is counted and repeated, not fatal;
  per-step log with wall time, hourly primitive dumps, daily and final state saves.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
EARTH = Path("$WS/aam/jw06earth")  # absolute path: this copy lives under aam/advlim470/pr480/prof
sys.path.insert(0, str(EARTH))
import jw06_shipped as jw06  # noqa: E402  (byte-identical copy of examples/jw06.py + .yaml)


def make(args, dyn_over, intg_over):
    import snapy

    device = torch.device(args.device)
    os.environ.update(DEVICE=device.type, DEVICE_ID="0")
    cfg = yaml.safe_load((EARTH / "jw06_shipped.yaml").read_text())
    n, m = args.resolution, args.subdivide
    if m < 1 or n % m or n // m < 6 or args.levels < 6:
        raise ValueError("each block needs at least six cells per axis, and equal subdivisions")
    bottom = jw06.bottom_height()
    cfg["geometry"]["bounds"].update(x1min=jw06.A + bottom)
    cfg["geometry"]["cells"].update(nx1=args.levels, nx2=n // m, nx3=n // m)
    cfg["distribute"].update(nb2=m, nb3=m, blocks_per_process=6 * m * m)
    if not args.plain_dynamics:
        # run_jw06.py --mode fp64 wrote these on the main tree; the x5f tree predates the keys
        cfg["dynamics"].update(precision="float64", anomaly=False, **{"perturbation-flux": False})
    cfg["dynamics"].update(dyn_over)
    cfg["integration"].update(execution="eager", **{"execution-strict": False})
    cfg["integration"].update(intg_over)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "deck_effective.yaml").write_text(yaml.safe_dump(cfg))
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as deck:
        yaml.safe_dump(cfg, deck)
        deck.flush()
        opts = snapy.MeshOptions.from_yaml(deck.name)
        opts.blocks_per_process(6 * m * m)
        opts.set_local_horizontal_cells(n // m, n // m)
        mesh = snapy.Mesh(opts)
    states = []
    coords = {}
    for rank, block in enumerate(mesh.blocks):
        block.to(device)
        coord = block.module("coord")
        beta, alpha = torch.meshgrid(
            coord.buffer("x3v").double(), coord.buffer("x2v").double(), indexing="ij"
        )
        face = block.get_layout().loc_of(rank)[2]
        lon, lat = snapy.coord.cs_ab_to_lonlat(snapy.coord.get_cs_face_name(face), alpha, beta)
        height = (coord.buffer("x1v").double() - jw06.A).clamp(bottom, 30000)
        p, rho, wind = jw06.initial_fields(lon[..., None], lat[..., None], height, not args.balanced)
        east = torch.zeros((3, *alpha.shape), dtype=alpha.dtype, device=device)
        east[2].fill_(1)
        snapy.coord.cs_sph_to_contra_(east, alpha, beta, face)
        w = torch.zeros_like(dict(block.named_buffers())["hydro.D"], dtype=torch.float64)
        w[snapy.kIPR], w[snapy.kIDN] = p, rho
        w[snapy.kIV1 : snapy.kIV3 + 1] = east[..., None] * wind
        states.append({"hydro_w": w})
        coords[f"b{rank}"] = dict(
            face=int(face),
            x1v=coord.buffer("x1v").double().cpu().numpy(),
            x1f=coord.buffer("x1f").double().cpu().numpy(),
            x2v=coord.buffer("x2v").double().cpu().numpy(),
            x3v=coord.buffer("x3v").double().cpu().numpy(),
            lon=lon.cpu().numpy(),
            lat=lat.cpu().numpy(),
            alpha=alpha.cpu().numpy(),
            beta=beta.cpu().numpy(),
        )
    t0, cycle0 = 0.0, 0
    if args.restart:
        saved = torch.load(args.restart, map_location="cpu", weights_only=False)
        if len(saved["states"]) != len(states):
            raise RuntimeError(f"restart has {len(saved['states'])} blocks, mesh has {len(states)}")
        for s, sv in zip(states, saved["states"]):
            w = sv["hydro_w"].to(device=device, dtype=torch.float64)
            if w.shape != s["hydro_w"].shape:
                raise RuntimeError(f"restart hydro_w {tuple(w.shape)} != mesh {tuple(s['hydro_w'].shape)}")
            s["hydro_w"] = w.contiguous()
        t0, cycle0 = float(saved["t"]), int(saved["cycle"])
    states, _ = mesh.initialize(states)
    return mesh, states, coords, bottom, t0, cycle0


def prim(block, state):
    return jw06.final_primitive(block, state)


def run(args):
    import snapy

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dyn_over = json.loads(args.dynamics) if args.dynamics else {}
    intg_over = json.loads(args.integration) if args.integration else {}
    mesh, states, coords, bottom, t0, cycle0 = make(args, dyn_over, intg_over)
    np.savez(out / "coords.npz", bottom=bottom, **{f"{k}_{f}": v for k, d in coords.items() for f, v in d.items()})
    g = 3  # nghost
    dt0 = mesh.max_time_step(states)
    cycle = cycle0
    retries = 0
    log = open(out / "steps.csv", "a")
    log.write("cycle,t,dt,dt_bound,retries,wall\n")
    print(json.dumps(dict(dt0=dt0, t0=t0, cycle0=cycle0, bottom=bottom, dynamics=dyn_over,
                          integration=intg_over, stages=args.stages, device=args.device,
                          restart=args.restart)), flush=True)

    def dump(tag):
        arrays = {}
        for b, (block, state) in enumerate(zip(mesh.blocks, states)):
            w = prim(block, state)[:, g:-g, g:-g, g:-g].cpu().numpy()
            arrays[f"b{b}_rho"] = w[snapy.kIDN]
            arrays[f"b{b}_press"] = w[snapy.kIPR]
            arrays[f"b{b}_vel1"] = w[snapy.kIV1]
            arrays[f"b{b}_vel2"] = w[snapy.kIV2]
            arrays[f"b{b}_vel3"] = w[snapy.kIV3]
        np.savez(out / f"prim_{tag}.npz", t=elapsed, cycle=cycle, retries=retries, **arrays)

    def save_state(name):
        torch.save({"t": elapsed, "cycle": cycle, "retries": retries,
                    "states": [{k: v.cpu() for k, v in s.items()} for s in states]}, out / name)

    elapsed = t0
    cap = t0 + args.days * 86400
    start = time.perf_counter()
    next_hour = t0
    next_day = t0 + 86400
    day_wall = []  # (model day index from t0, wall seconds at the first step ending past it)
    steps_in_run = 0
    while elapsed < cap - 1e-6 and steps_in_run < args.max_steps:
        if elapsed >= next_hour - 1e-6:
            dump(f"h{int(round((elapsed - t0) / 3600)):04d}")
            next_hour += args.dump_hours * 3600
        bound = mesh.max_time_step(states)
        step = min(bound, cap - elapsed, dt0)
        if not math.isfinite(step) or step <= 0:
            raise RuntimeError(f"invalid timestep {step}")
        mesh.set_cycle(cycle + 1)
        for stage in range(args.stages):
            torch.cuda.nvtx.range_push(f"step{cycle + 1}/stage{stage}")
            mesh.forward(states, step, stage)
            torch.cuda.nvtx.range_pop()
        if mesh.check_redo(states):
            retries += 1
            print(f"REDO cycle={cycle + 1} t={elapsed:.1f} dt={step:.3f} retries={retries}", flush=True)
            if retries > args.max_retries:
                print(f"ABORT retries>{args.max_retries}", flush=True)
                break
            continue
        cycle += 1
        steps_in_run += 1
        elapsed += step
        wall = time.perf_counter() - start
        log.write(f"{cycle},{elapsed:.3f},{step:.6f},{bound:.6f},{retries},{wall:.2f}\n")
        if elapsed >= next_day - 1e-6:
            day_wall.append((len(day_wall) + 1, wall))
            save_state(f"state_d{int(round(elapsed / 86400)):02d}.pt")
            next_day += 86400
            print(f"DAY {len(day_wall)} t={elapsed:.1f} wall={wall:.1f} retries={retries}", flush=True)
        if steps_in_run % args.flush_every == 0:
            log.flush()
            print(f"STEP {cycle} t={elapsed:.1f} dt={step:.3f} bound={bound:.3f} retries={retries} wall={wall:.1f}", flush=True)
        if wall > args.wall_cap:
            print(f"WALL_CAP reached at cycle {cycle} t={elapsed:.1f}", flush=True)
            break
    log.flush()
    dump(f"h{int(round((elapsed - t0) / 3600)):04d}_final")
    save_state("state_final.pt")
    if args.device == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - start
    summary = dict(steps=steps_in_run, cycle_end=cycle, t_start=t0, t_end=elapsed, model_days=(elapsed - t0) / 86400,
                   wall_seconds=wall, wall_per_model_day=wall / max((elapsed - t0) / 86400, 1e-9),
                   day_wall=day_wall, retries=retries, dt0=dt0,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--levels", type=int, default=26)
    parser.add_argument("--subdivide", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--plain-dynamics", action="store_true", help="do not add precision/anomaly/perturbation-flux keys (x5f tree)")
    parser.add_argument("--dynamics", help='JSON overrides of the dynamics block, e.g. {"acoustic-filter": true}')
    parser.add_argument("--integration", help='JSON overrides of the integration block, e.g. {"implicit-scheme": 9, "cfl": 1.35}')
    parser.add_argument("--stages", type=int, default=3, help="RK stages per step: 3 for rk3, 4 for rk3s4")
    parser.add_argument("--restart", help="state_dNN.pt from run_jw06.py / this driver")
    parser.add_argument("--days", type=float, default=2.0, help="model days to run from the restart time")
    parser.add_argument("--max-steps", type=int, default=10**9)
    parser.add_argument("--max-retries", type=int, default=400)
    parser.add_argument("--dump-hours", type=float, default=1.0)
    parser.add_argument("--flush-every", type=int, default=20)
    parser.add_argument("--wall-cap", type=float, default=3600.0)
    parser.add_argument("--out", required=True)
    run(parser.parse_args())
