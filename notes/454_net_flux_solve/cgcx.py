"""Growth per step of a small rescaled perturbation about a contact at rest, with the implicit clamp meters.

usage: python contact_growth_clamp.py ARM DT SEED [NSTEPS LAST PAIR_EVERY]
ARM: a = key off, b = key in the first solve only, c = key in both solves (acoustic filter on in all three).
TESTS must name the repository's tests directory; PYTHONPATH the installed build of the branch.
Same case, seeds and growth measure as grow.py in the earlier note (water 0.80/0.05, 10 m/s2).
The meters are read after each step. clamp_residual is a running maximum that no solver code reads, so it is
zeroed before each step; dry_clamp_step is zeroed by the solver itself at the start of a step.
Every PAIR_EVERY steps, separate meshes take one step from the same state with each arm.
"""
import json, math, os, sys
sys.path.insert(0, os.environ["TESTS"])
import numpy as np, torch, yaml
import snapy
from test_vic_counterflow import CASE, contact, initialize

torch.set_num_threads(1); torch.set_grad_enabled(False)
arm, dt, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
ns, last, every = [int(x) for x in sys.argv[4:7]] if len(sys.argv) > 6 else (500, 400, 10)
R3 = [0, 5, 6]; G = 10.; AMP = 1e-3; DX = 1200. * dt
MW0 = torch.tensor([.85 * .002016 + .15 * .004002602], dtype=torch.float64)[0]  # as in the earlier script, to the last bit
ARMS = {"R1": (False, True, 0), "a": (True, False, 0), "b": (True, True, 0), "x": (False, True, 0), "c": (True, True, 1)}

class Run:
    def __init__(self, name):
        active, key, self.second = ARMS[name]; c = yaml.safe_load(CASE)
        c["integration"]["cfl"] = 1.2; c["dynamics"]["acoustic-filter"] = active
        c["forcing"]["const-gravity"]["grav1"] = -G; c["geometry"]["bounds"]["x2max"] = 8 * DX
        self.m, self.b, self.sl, w = contact("cpu", c, enabled=key); self.eos = self.b.module("hydro.eos")
        y = w[6].clone(); y[..., :24] = .8; w[6] = y; w[5] = (1 - y) * (.15 * .004002602 / MW0); w[0] = 1.
        w[0] = self.eos.compute("W->T", (w,)) / 348.
        self.w0 = snapy.balance_column(w, w.new_full((48,), 500.), G)[0]
        buf = dict(self.b.named_buffers())
        self.res, self.dry = buf["hydro.icorr.clamp_residual"], buf["hydro.icorr.dry_clamp_step"]
    def step(self, s, n, stages=3):
        os.environ["SNAP_DIAG_SECOND"] = str(self.second); self.res.zero_(); self.m.set_cycle(n)
        for k in range(stages): self.m.forward(s, dt, k)
        return float(self.dry.max()), float(self.res.max())

A = Run(arm); sl = A.sl; s = initialize(A.m, A.w0); full = s[0]["hydro_u"].clone(); u0 = full[sl].clone()
def prim(u):
    f = full.clone(); f[sl] = u; w = A.eos.compute("U->W", (f,))
    return w[sl].clone(), A.eos.compute("W->T", (w,))[sl[1:]].clone()
T0 = prim(u0)[1]; p0 = A.w0[4].clone()
def norm(u):
    w, T = prim(u)
    return max(float((T - T0).abs().max()), float((w[4] / p0 - 1).abs().max()) * 348, float(w[1:4].abs().max()) * .348)
load = lambda M, u: initialize(M.m, prim(u)[0])

rest = load(A, u0); A.step(rest, 1); drift = norm(rest[0]["hydro_u"][sl])
P = {k: Run(k) for k in "abc"} if every else {}
d = torch.zeros_like(u0); gen = torch.Generator().manual_seed(seed)
d[1:3] = 5e-5 * torch.randn(d[1:3].shape, dtype=d.dtype, generator=gen) * u0[R3].sum(0); d *= AMP / norm(u0 + d)
growth, own, pair = [], [], []
for n in range(ns):
    if every and n % every == 0:
        pair.append([P[k].step(load(P[k], u0 + d), n + 1) for k in "abc"])
    s = load(A, u0 + d); own.append(A.step(s, n + 1)); d = s[0]["hydro_u"][sl] - u0
    x = norm(u0 + d); growth.append(x / AMP); d *= AMP / x
    if not math.isfinite(x): break
l = np.log(growth[-last:]); T = prim(u0 + d)[1] - T0
r = {}
for k in ("R1", "b", "c"):  # one stage from the same grown state: is the filter / second-solve key active?
    M = Run(k); st = load(M, u0 + d); M.step(st, 1, 1); _, kk, j, i = M.sl
    r[k] = (M.b.buffer("hydro.F1")[6, kk, j, i.start + 1:i.stop].clone(), st[0]["hydro_u"][M.sl].clone())
F = float(r["b"][0].abs().max())
out = dict(arm=arm, dt=dt, seed=seed, steps=len(growth), last=last, growth=math.exp(l.mean()),
           growth_min=math.exp(l.min()), growth_max=math.exp(l.max()), rest_drift_over_amp=drift / AMP,
           column_variation=float((T - T.mean(1, keepdim=True)).abs().max() / T.abs().max()),
           filter_dF=float((r["b"][0] - r["R1"][0]).abs().max()) / F, key2_dF=float((r["c"][0] - r["b"][0]).abs().max()) / F,
           factors=growth, own_dry_residual=own, pair_every=every, pair_abc_dry_residual=pair)
print(json.dumps(out))
