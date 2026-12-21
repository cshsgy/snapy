"""JW06 Earth deck (examples/jw06.yaml as shipped) with per-step diagnostics for the limits study.

The initial state and the step loop follow examples/jw06.py (main d089d4bf) verbatim; the
only additions are (1) an optional override of integration keys (e.g. implicit-scheme),
(2) a per-step log of dt and the surface-pressure minimum, (3) hourly primitive dumps and
daily state saves, (4) a wall-time cap.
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
sys.path.insert(0, str(HERE))
import jw06_shipped as jw06  # noqa: E402  (byte-identical copy of examples/jw06.py + .yaml)


def make(args, overrides):
    """examples/jw06.py make() with one extra line: cfg['integration'].update(overrides)."""
    import snapy

    device = torch.device(args.device)
    os.environ.update(DEVICE=device.type, DEVICE_ID="0")
    cfg = yaml.safe_load((HERE / "jw06_shipped.yaml").read_text())
    n, m = args.resolution, args.subdivide
    if m < 1 or n % m or n // m < 6 or args.levels < 6:
        raise ValueError("each block needs at least six cells per axis, and equal subdivisions")
    bottom = jw06.bottom_height()
    cfg["geometry"]["bounds"].update(x1min=jw06.A + bottom)
    cfg["geometry"]["cells"].update(nx1=args.levels, nx2=n // m, nx3=n // m)
    cfg["distribute"].update(nb2=m, nb3=m, blocks_per_process=6 * m * m)
    anomaly = args.mode != "fp64"
    split_flux = cfg["dynamics"].get("perturbation-flux", True) if args.mode == "fp32" else anomaly
    cfg["dynamics"].update(
        precision="float32" if args.mode == "fp32" else "float64",
        anomaly=anomaly,
        **{"perturbation-flux": split_flux},
    )
    cfg["integration"].update(
        execution=args.execution, **{"execution-strict": args.execution == "cuda-graph"}
    )
    cfg["integration"].update(overrides)  # the only departure from examples/jw06.py
    (Path(args.out) / "deck_effective.yaml").write_text(yaml.safe_dump(cfg))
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
        )
    states, _ = mesh.initialize(states)
    return mesh, states, coords, bottom


def prim(block, state):
    return jw06.final_primitive(block, state)


def run(args):
    import snapy

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = json.loads(args.integration) if args.integration else {}
    mesh, states, coords, bottom = make(args, overrides)
    np.savez(out / "coords.npz", bottom=bottom, **{f"{k}_{f}": v for k, d in coords.items() for f, v in d.items()})
    g = 3  # nghost
    dt0 = mesh.max_time_step(states)
    cycle = 0
    log = open(out / "steps.csv", "a")
    log.write("cycle,t,dt,dt_bound,ps_min,ps_min_block,psl_min,psl_min_block,wall\n")
    print(json.dumps(dict(dt0=dt0, bottom=bottom, overrides=overrides, device=args.device)), flush=True)

    def advance(step):
        nonlocal cycle
        cycle += 1
        mesh.set_cycle(cycle)
        for stage in range(3):
            mesh.forward(states, step, stage)
        if mesh.check_redo(states):
            raise RuntimeError(f"mesh rejected the RK3 timestep of {step} seconds")

    RD = 8.314462618 / 0.02896  # J/(kg K) for the deck's dry composition (O 0.42, N 1.56, Ar 0.01)
    z_bot = {b: float(coords[f"b{b}"]["x1v"][g] - jw06.A) for b in range(len(mesh.blocks))}

    def ps_min():
        """(bottom-level p min, block), (sea-level-reduced p min, block); reduction p*exp(g z/(R T)) with the bottom level's own T."""
        best = (float("inf"), -1)
        best_sl = (float("inf"), -1)
        for b, (block, state) in enumerate(zip(mesh.blocks, states)):
            w = prim(block, state)
            pb = w[snapy.kIPR, g:-g, g:-g, g]
            tb = pb / (w[snapy.kIDN, g:-g, g:-g, g] * RD)
            v = pb.min().item()
            vsl = (pb * torch.exp(jw06.G * z_bot[b] / (RD * tb))).min().item()
            if v < best[0]:
                best = (v, b)
            if vsl < best_sl[0]:
                best_sl = (vsl, b)
        return best, best_sl

    def dump(tag):
        arrays = {}
        for b, (block, state) in enumerate(zip(mesh.blocks, states)):
            w = prim(block, state)[:, g:-g, g:-g, g:-g].cpu().numpy()
            arrays[f"b{b}_rho"] = w[snapy.kIDN]
            arrays[f"b{b}_press"] = w[snapy.kIPR]
            arrays[f"b{b}_vel1"] = w[snapy.kIV1]
            arrays[f"b{b}_vel2"] = w[snapy.kIV2]
            arrays[f"b{b}_vel3"] = w[snapy.kIV3]
        np.savez(out / f"prim_{tag}.npz", t=elapsed, cycle=cycle, **arrays)

    elapsed = 0.0
    start = time.perf_counter()
    next_hour = 0.0
    next_day = 0.0
    cap = args.days * 86400
    while elapsed < cap and cycle < args.max_steps:
        if elapsed >= next_hour:
            dump(f"h{int(round(elapsed / 3600)):04d}")
            next_hour += args.dump_hours * 3600
        if elapsed >= next_day:
            torch.save({"t": elapsed, "cycle": cycle, "states": [{k: v.cpu() for k, v in s.items()} for s in states]}, out / f"state_d{int(round(elapsed / 86400)):02d}.pt")
            next_day += 86400
        bound = mesh.max_time_step(states)
        step = min(bound, cap - elapsed, dt0)
        if not math.isfinite(step) or step <= 0:
            raise RuntimeError(f"invalid timestep {step}")
        advance(step)
        elapsed += step
        (pm, pb), (psl, pslb) = ps_min()
        wall = time.perf_counter() - start
        log.write(f"{cycle},{elapsed:.3f},{step:.6f},{bound:.6f},{pm:.3f},{pb},{psl:.3f},{pslb},{wall:.2f}\n")
        if cycle % args.flush_every == 0:
            log.flush()
            print(f"STEP {cycle} t={elapsed:.1f} dt={step:.3f} bound={bound:.3f} ps_min={pm:.1f} b{pb} psl_min={psl:.1f} b{pslb} wall={wall:.1f}", flush=True)
        if wall > args.wall_cap:
            print(f"WALL_CAP reached at cycle {cycle} t={elapsed:.1f}", flush=True)
            break
    log.flush()
    dump(f"h{int(round(elapsed / 3600)):04d}_final")
    torch.save({"t": elapsed, "cycle": cycle, "states": [{k: v.cpu() for k, v in s.items()} for s in states]}, out / "state_final.pt")
    if args.device == "cuda":
        torch.cuda.synchronize()
    print(json.dumps(dict(steps=cycle, model_seconds=elapsed, wall_seconds=time.perf_counter() - start, dt0=dt0, peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--levels", type=int, default=26)
    parser.add_argument("--subdivide", type=int, default=1)
    parser.add_argument("--mode", choices=("fp64", "split64", "fp32"), default="fp64")
    parser.add_argument("--execution", choices=("eager", "cuda-graph"), default="eager")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--integration", help='JSON overrides of the integration block, e.g. {"implicit-scheme": 9}')
    parser.add_argument("--days", type=float, default=12.0)
    parser.add_argument("--max-steps", type=int, default=10**9)
    parser.add_argument("--dump-hours", type=float, default=1.0)
    parser.add_argument("--flush-every", type=int, default=10)
    parser.add_argument("--wall-cap", type=float, default=6600.0)
    parser.add_argument("--out", required=True)
    run(parser.parse_args())
