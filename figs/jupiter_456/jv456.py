"""Jupiter split-settling test (Xi 1798130823): one simulated day from the six-day control state with #456's ColumnSettling applied
after each accepted step, or the native settling control. Diagnostics per step: dt, bound, dt_x1, max|u1|, operator wall time,
mass/energy totals, per-species column condensate mass and bottom-layer (fallout) mass.
Usage: python jv456.py --deck deck.yaml --load state.pt --arm {native,substep,semilag} --out DIR [--days 1] [--max-steps N]
Env: DEVICE=cuda DEVICE_ID=0 (layout device). Chemistry stays off (not set), as in the Stage 1 chain."""
import argparse, json, math, os, sys, time, tempfile
import torch, yaml
import snapy

ap = argparse.ArgumentParser()
ap.add_argument("--deck", required=True); ap.add_argument("--load", required=True); ap.add_argument("--arm", required=True, choices=["native", "noop", "substep", "semilag"])
ap.add_argument("--out", required=True); ap.add_argument("--days", type=float, default=1.0); ap.add_argument("--max-steps", type=int, default=100000)
ap.add_argument("--max-retries", type=int, default=60); ap.add_argument("--speed", type=float, default=2.0); ap.add_argument("--cfl-sub", type=float, default=0.9)
ap.add_argument("--skip-op-cycles", default=""); ap.add_argument("--dump-op-cycles", default=""); ap.add_argument("--dump-stages", default=""); ap.add_argument("--dump-dir", default=""); ap.add_argument("--diag-argmax", default="off", choices=["off", "on"]); ap.add_argument("--start-cycle", type=int, default=0); ap.add_argument("--start-t", type=float, default=0.0); ap.add_argument("--clamp-negative", default="off", choices=["off", "on"]); ap.add_argument("--species", default="H2O(l,p);NH3(s,p);NH4SH(s,p)"); ap.add_argument("--save-state", default=""); ap.add_argument("--chemistry", default="on", choices=["on", "off"]); ap.add_argument("--diag-species", default="H2O(l);NH3(s);NH4SH(s)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.deck))
if a.arm in ("substep", "semilag") and "sedimentation" in cfg: raise SystemExit("operator arms need the sedimentation section removed")
if a.arm == "native" and "sedimentation" not in cfg: raise SystemExit("native arm needs the sedimentation section")
device = torch.device("cuda", int(os.environ.get("DEVICE_ID", "0"))) if os.environ.get("DEVICE", "cuda") == "cuda" else torch.device("cpu")
with tempfile.NamedTemporaryFile("w", suffix=".yaml") as deck:
    yaml.safe_dump(cfg, deck); deck.flush()
    opts = snapy.MeshOptions.from_yaml(deck.name)
    opts.blocks_per_process(int(cfg["distribute"].get("blocks_per_process", 6)))
    mesh = snapy.Mesh(opts)
nb = len(mesh.blocks)
try:
    saved = torch.jit.load(a.load, map_location="cpu").state_dict(); fmt = "jit"
except Exception:
    raw = torch.load(a.load, map_location="cpu", weights_only=True); fmt = "list"  # my own --save-state format: [{hydro_w, hydro_u, ...} per block]
    saved = {str(i): d["hydro_w"] for i, d in enumerate(raw)}
print("load format", fmt, flush=True)
assert len(saved) == nb, f"dump has {len(saved)} blocks, mesh {nb}"
states = []
for rank, block in enumerate(mesh.blocks):
    block.to(device)
    w = saved[str(rank)].to(device=device, dtype=torch.float64).contiguous()
    shape = dict(block.named_buffers())["hydro.D"].shape
    assert tuple(w.shape) == tuple(shape), f"block {rank}: dump {tuple(w.shape)} vs mesh {tuple(shape)}"
    states.append({"hydro_w": w})
states, _ = mesh.initialize(states)
if a.chemistry == "on":
    import kintera
    ko = kintera.KineticsOptions.from_yaml(a.deck)
    if hasattr(mesh, "set_chemistry"): mesh.set_chemistry(ko)
    else:
        for block in mesh.blocks: block.set_chemistry(ko)
print("chemistry", a.chemistry, flush=True)
g = 3
thermo_names = list(mesh.blocks[0].module("hydro.eos.thermo").options.species())
species = [s for s in a.species.split(";") if s]
rows = {s: 4 + thermo_names.index(s) for s in species}
diag = [s for s in a.diag_species.split(";") if s]; drows = {s: 4 + thermo_names.index(s) for s in diag}
gmag = abs(float(cfg["forcing"]["const-gravity"]["grav1"]))
cfl = float(cfg["integration"]["cfl"]); adv_cfl = float(cfg["integration"].get("implicit-advection-cfl", 1.0))
ops = []
if a.arm in ("substep", "semilag"):
    from snapy.sedimentation import ColumnSettling
    method = "substep" if a.arm == "substep" else "semi-lagrangian"
    for block in mesh.blocks:
        ops.append([ColumnSettling(block, s, a.speed, method=method, bottom="closed", cfl=a.cfl_sub) for s in species])
vol = []; dx1 = []; zc = []
for block in mesh.blocks:
    coord = block.module("coord")
    v = coord.cell_volume().to(torch.float64)
    vol.append(v[g:-g, g:-g, g:-g] if v.dim() == 3 else v)
    x1f = coord.buffer("x1f").double(); dx1.append((x1f[1:] - x1f[:-1])[g:-g] if x1f.numel() > 1 else None)
    zc.append(coord.buffer("x1v").double()[g:-g])
def totals():
    mass = energy = 0.0; col = {s: 0.0 for s in species}; bot = {s: 0.0 for s in species}; maxu1 = 0.0
    for b, s in enumerate(states):
        u = s["hydro_u"][:, g:-g, g:-g, g:-g]; w = s["hydro_w"][:, g:-g, g:-g, g:-g]
        mass += float((u[snapy.kIDN] * vol[b]).sum()); energy += float(((u[snapy.kIPR] + u[snapy.kIDN] * gmag * zc[b]) * vol[b]).sum())
        for sp, r in drows.items(): col[sp] = col.get(sp, 0.0) + float((u[r] * vol[b]).sum())
        for sp, r in rows.items():
            col[sp] += float((u[r] * vol[b]).sum()); bot[sp] += float((u[r][..., 0] * vol[b][..., 0]).sum())
        maxu1 = max(maxu1, float(w[snapy.kIV1].abs().max()))
    return mass, energy, col, bot, maxu1
def dt_x1_bound():
    best = float("inf")
    for b, s in enumerate(states):
        w = s["hydro_w"][:, g:-g, g:-g, g:-g]; u1 = w[snapy.kIV1].abs().clamp_min(1e-30)
        best = min(best, float((dx1[b] * adv_cfl / u1).min()))
    return best
m0, e0, col0, bot0, u0 = totals()
print(json.dumps(dict(arm=a.arm, blocks=nb, species=rows, cfl=cfl, advection_cfl=adv_cfl, mass0=m0, energy0=e0, col0=col0, bot0=bot0, maxu1_0=u0)), flush=True)
log = open(os.path.join(a.out, "steps.csv"), "w"); log.write("cycle,t,dt,bound,dt_x1,maxu1,retries,wall,op_wall,mass,energy," + ",".join(f"col_{s}" for s in species) + "," + ",".join(f"bot_{s}" for s in species) + "," + ",".join(f"col_{s}" for s in diag) + "," + ",".join(f"min_{s}" for s in species) + "," + ",".join(f"negmass_{s}" for s in species) + ",nsub\n")
clamped = {s: 0.0 for s in species}; nsub_total = 0; nsub_max = 0; negsteps = 0
t = a.start_t; cap = a.start_t + a.days * 86400.0; cycle = a.start_cycle; steps = 0; retries = 0; op_wall = 0.0; start = time.perf_counter()
while t < cap - 1e-6 and steps < a.max_steps:
    bound = mesh.max_time_step(states); dt = min(bound, cap - t)
    dtx1 = dt_x1_bound()
    mesh.set_cycle(cycle + 1)
    dumpc = {int(x) for x in a.dump_stages.split(",") if x}
    if (cycle + 1) in dumpc and a.dump_dir:
        os.makedirs(a.dump_dir, exist_ok=True)
        torch.save([s["hydro_w"].detach().cpu().clone() for s in states], os.path.join(a.dump_dir, f"w_c{cycle+1}_r{retries}_in.pt"))
    for stage in range(3):
        mesh.forward(states, dt, stage)
        if (cycle + 1) in dumpc and a.dump_dir:
            if device.type == "cuda": torch.cuda.synchronize()
            torch.save([s["hydro_w"].detach().cpu().clone() for s in states], os.path.join(a.dump_dir, f"w_c{cycle+1}_r{retries}_s{stage}.pt"))
    if a.diag_argmax == "on":
        best = None
        for b, s in enumerate(states):
            w = s["hydro_w"][:, g:-g, g:-g, g:-g]; u1 = w[snapy.kIV1].abs(); idx = int(u1.argmax()); kk, jj, ii = [int(x) for x in torch.unravel_index(torch.tensor(idx), u1.shape)]
            v = float(u1.flatten()[idx]); rmin = float(w[snapy.kIDN].min()); pmin = float(w[snapy.kIPR].min())
            if best is None or v > best[0]: best = (v, b, kk, jj, ii)
            print(f"ARGMAX cycle={cycle+1} block={b} maxu1={v:.4f} at k={kk} j={jj} i={ii} rho_min={rmin:.4e} p_min={pmin:.4e}", flush=True)
        print(f"ARGMAX cycle={cycle+1} global maxu1={best[0]:.4f} block={best[1]} k={best[2]} j={best[3]} i={best[4]}", flush=True)
    if mesh.check_redo(states):
        retries += 1; print(f"REDO cycle={cycle+1} t={t:.1f} dt={dt:.3f} retries={retries}", flush=True)
        if retries > a.max_retries: print("ABORT retries", flush=True); break
        continue
    mins = {}; negm = {}
    for sp, r in rows.items():
        mn = float("inf"); nm = 0.0
        for b, s in enumerate(states):
            ui = s["hydro_u"][r, g:-g, g:-g, g:-g]
            mn = min(mn, float(ui.min())); nm += float((ui.clamp_max(0.0) * vol[b]).sum())
            if a.clamp_negative == "on" and mn < 0: ui.clamp_(min=0.0)
        mins[sp] = mn; negm[sp] = nm
        if a.clamp_negative == "on": clamped[sp] += -nm
    if any(v < 0 for v in mins.values()):
        negsteps += 1
        if negsteps <= 5 or negsteps % 20 == 0: print("NEG cycle=%d " % (cycle + 1) + " ".join(f"{sp}:min={mins[sp]:.3e},negmass={negm[sp]:.3e}" for sp in species) + (" clamped" if a.clamp_negative == "on" else ""), flush=True)
    nsub = 0
    if ops and a.arm == "substep":
        op0 = ops[0][0]; nsub = max(1, math.ceil(a.speed * dt * float(op0.max_rate) / op0.cfl)); nsub_total += nsub; nsub_max = max(nsub_max, nsub)
    elif ops: nsub = 1
    skipc = {int(x) for x in a.skip_op_cycles.split(",") if x}; dumpo = {int(x) for x in a.dump_op_cycles.split(",") if x}
    if ops and (cycle + 1) in skipc: print(f"SKIPOP cycle={cycle+1} operator call skipped", flush=True)
    if ops and (cycle + 1) not in skipc:
        if device.type == "cuda": torch.cuda.synchronize()
        if (cycle + 1) in dumpo and a.dump_dir:
            os.makedirs(a.dump_dir, exist_ok=True)
            torch.save([{"hydro_w": s["hydro_w"].detach().cpu().clone(), "hydro_u": s["hydro_u"].detach().cpu().clone()} for s in states], os.path.join(a.dump_dir, f"op_c{cycle+1}_before.pt"))
        o0 = time.perf_counter()
        for b, s in enumerate(states):
            for op in ops[b]: op.advance(s["hydro_u"], dt)
        mesh.exchange_ghost_zones([{"hydro_u": s["hydro_u"]} for s in states])
        for block, s in zip(mesh.blocks, states):
            eos = block.module("hydro.eos"); s["hydro_w"].copy_(eos.compute("U->W", (s["hydro_u"],)))
        if device.type == "cuda": torch.cuda.synchronize()
        op_wall += time.perf_counter() - o0
        if (cycle + 1) in dumpo and a.dump_dir:
            torch.save([{"hydro_w": s["hydro_w"].detach().cpu().clone(), "hydro_u": s["hydro_u"].detach().cpu().clone()} for s in states], os.path.join(a.dump_dir, f"op_c{cycle+1}_after.pt"))
    cycle += 1; steps += 1; t += dt
    m, e, col, bot, mu = totals(); wall = time.perf_counter() - start
    which = "x1" if abs(bound - dtx1) / bound < 5e-3 else "other"
    log.write(f"{cycle},{t:.3f},{dt:.6f},{bound:.6f},{dtx1:.6f},{mu:.6f},{retries},{wall:.3f},{op_wall:.3f},{m!r},{e!r}," + ",".join(repr(col[s]) for s in species) + "," + ",".join(repr(bot[s]) for s in species) + "," + ",".join(repr(col[s]) for s in diag) + "," + ",".join(repr(mins[s]) for s in species) + "," + ",".join(repr(negm[s]) for s in species) + f",{nsub}\n")
    print(f"STEP cycle={cycle} t={t:.1f} dt={dt:.3f} bound={bound:.3f} dt_x1={dtx1:.3f} binds={which} maxu1={mu:.4f} retries={retries} wall={wall:.1f} op_wall={op_wall:.2f} dmass={(m-m0)/m0:.3e} denergy={(e-e0)/abs(e0):.3e}", flush=True)
log.close()
if device.type == "cuda": torch.cuda.synchronize()
wall = time.perf_counter() - start; m, e, col, bot, mu = totals()
summary = dict(arm=a.arm, steps=steps, retries=retries, t_end=t, wall_s=wall, wall_per_simday=wall / max(t / 86400, 1e-9), op_wall_s=op_wall, op_share=op_wall / max(wall, 1e-9),
               mass0=m0, mass_end=m, dmass_rel=(m - m0) / m0, energy0=e0, energy_end=e, denergy_rel=(e - e0) / abs(e0),
               col0=col0, col_end=col, bot0=bot0, bot_end=bot, maxu1_end=mu, mean_dt=t / max(steps, 1),
               clamp_negative=a.clamp_negative, clamped_mass=clamped, negative_steps=negsteps, nsub_total=nsub_total, nsub_max=nsub_max)
prof = {"z": [float(z) for z in zc[0]], "species": {}}
for sp, r in list(rows.items()) + list(drows.items()):
    acc = None
    for b, s in enumerate(states):
        m = (s["hydro_u"][r, g:-g, g:-g, g:-g] * vol[b]).sum(dim=(0, 1)); acc = m if acc is None else acc + m
    prof["species"][sp] = [float(x) for x in acc]
open(os.path.join(a.out, "profiles.json"), "w").write(json.dumps(prof)); print("PROFILES written", flush=True)
open(os.path.join(a.out, "summary.json"), "w").write(json.dumps(summary, indent=1)); print("SUMMARY " + json.dumps(summary), flush=True)
if a.save_state: torch.save([{k: v.detach().cpu().clone() for k, v in s.items() if torch.is_tensor(v)} for s in states], a.save_state); print("SAVED", a.save_state, flush=True)
