#!/usr/bin/env python3
"""#480 CUDA seat: run the PR's resting-column mesh (tests/test_acoustic_filter_rest.py make_mesh + its initial state)
with the acoustic filter ON or OFF for a fixed number of steps and save hydro_u after every step, so two builds
(head vs main) can be compared bitwise. --compare a.pt b.pt prints the verdict.
  python filteroff_bitwise.py --snapy <tree> --n 12 --steps 30 --filter off --cfl 0.5 --device cuda --out x.pt
"""
import argparse, os, sys, tempfile, hashlib
ap = argparse.ArgumentParser()
ap.add_argument("--snapy"); ap.add_argument("--n", type=int, default=12); ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--filter", choices=["on", "off"], default="off"); ap.add_argument("--cfl", type=float, default=None)
ap.add_argument("--device", default="cuda"); ap.add_argument("--out"); ap.add_argument("--column", action="store_true")
ap.add_argument("--compare", nargs=2)
a = ap.parse_args()
import torch, yaml
if a.compare:
    x, y = (torch.load(p, weights_only=False) for p in a.compare)
    same_cfg = x["cfg"] == y["cfg"]
    first = None; maxd = 0.0
    for i, (u, v) in enumerate(zip(x["hydro_u"], y["hydro_u"])):
        if not torch.equal(u, v):
            if first is None: first = i + 1
            maxd = max(maxd, float((u.double() - v.double()).abs().max()))
    dts = x["dt"] == y["dt"]
    print(f"BITWISE {os.path.basename(a.compare[0])} vs {os.path.basename(a.compare[1])}: cfg_same={same_cfg} steps={len(x['hydro_u'])}/{len(y['hydro_u'])} "
          f"{'identical' if first is None and dts else 'DIFFERENT'} first_diff_step={first} max_abs_diff={maxd:.3e} dt_identical={dts} "
          f"final_sha_a={x['final_sha'][:12]} final_sha_b={y['final_sha'][:12]}")
    sys.exit(0)
sys.path.insert(0, os.path.join(a.snapy, "tests"))
import test_acoustic_filter_rest as T  # noqa: E402
os.environ.update(DEVICE=a.device, DEVICE_ID="0")
orig = T.MeshOptions
FLAG = a.filter == "on"; CFL = a.cfl if a.cfl is not None else (1.5 if FLAG else 0.5)
class MO:  # rewrite the deck the test writes: filter flag and cfl
    @staticmethod
    def from_yaml(path):
        cfg = yaml.safe_load(open(path))
        cfg["dynamics"]["acoustic-filter"] = FLAG; cfg["integration"]["cfl"] = CFL
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(cfg, f); p = f.name
        try: return orig.from_yaml(p)
        finally: os.unlink(p)
T.MeshOptions = MO
mesh = T.make_mesh(a.n, a.device); block = mesh.blocks[0]
z = block.module("coord").buffer("x1v").double().cpu()
if a.column:
    inner = [torch.tensor([float(x) for x in c.split()]) for c in (T.P, T.RHO)]
    p, rho = (torch.nn.functional.pad(c.double(), (3, 3)) for c in inner)
    for c in (p, rho): c[:3], c[-3:] = c[3], c[-4]
else:
    p = 1.0e5 * torch.exp(-T.GRAV * z / (T.RD * 250.0)); rho = p / (T.RD * 250.0)
w = torch.zeros(block.module("hydro").buffer("D").shape, dtype=torch.float64)
gen = torch.Generator().manual_seed(0)
dT = T.NOISE * torch.randn(w[T.kIDN].shape, generator=gen, dtype=torch.float64)
w[T.kIPR] = p; w[T.kIDN] = rho * (1.0 - dT * rho * T.RD / p)
states, _ = mesh.initialize([{"hydro_w": w.to(a.device)}])
us, dts, redo = [], [], 0
for step in range(1, a.steps + 1):
    dt = mesh.max_time_step(states); mesh.set_cycle(step)
    for stage in range(3): mesh.forward(states, dt, stage)
    r = mesh.check_redo(states); redo += int(r != 0)
    us.append(states[0]["hydro_u"].detach().cpu().clone()); dts.append(float(dt))
final_sha = hashlib.sha256(us[-1].numpy().tobytes()).hexdigest()
wmax = float((us[-1][T.kIV1] / us[-1][T.kIDN])[3:-3, 3:-3, 3:-3].abs().max())
cfg = {"n": a.n, "steps": a.steps, "filter": a.filter, "cfl": CFL, "device": a.device, "column": a.column, "dtype": str(us[-1].dtype)}
if a.out:
    torch.save({"cfg": cfg, "hydro_u": us, "dt": dts, "redo": redo, "final_sha": final_sha}, a.out)
print(f"FOB_RESULT n={a.n} filter={a.filter} cfl={CFL} device={a.device} column={a.column} steps={a.steps} redo={redo} dt_last={dts[-1]:.3f} max|w|={wmax:.3e} final_sha={final_sha[:16]}")
