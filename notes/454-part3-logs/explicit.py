"""A vapour contact carried at -40 m/s through an isothermal closed column: snapy alone, CPU.
usage: python repro_moving_contact_gravity.py [grav1 ...]      (default: 0 -1e-6 -1e-3 -10)
T = 348 K everywhere at t = 0. Without x1 gravity, and with it, the exact solution keeps T = 348 K away from the ends:
uniform velocity, no compression. Prints the peak |T - 348| in the 32 layers around the middle after 25 s."""
import sys, tempfile, torch, yaml, snapy
DECK = """
reference-state: {Tref: 0., Pref: 100000.}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5, phase: gas}
- {name: He, composition: {He: 1}, cv_R: 1.5, phase: gas}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3., phase: gas}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 192000., x2min: 0., x2max: 6400000., x3min: 0., x3max: 1.}
  cells: {nx1: 384, nx2: 1, nx3: 1, nghost: 3}
distribute: {layout: slab, backend: gloo, nb2: 1, nb3: 1, blocks_per_process: 1}
dynamics:
  precision: float64
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: true, shock: true}
    horizontal: {type: weno5, scale: true, shock: true}
  riemann-solver: {type: hllc}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic, x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
integration: {type: rk3, cfl: 0.3, implicit-scheme: 0, nlim: -1, tlim: 1.e9, ncycle_out: 0, execution: eager}
forcing: {const-gravity: {grav1: 0.}}
outputs: []
"""
RU = 8.314462618; MU = torch.tensor([.002016, .004002602, .018015], dtype=torch.float64)
def run(g, n=384, T0=348., dt=0.3125, steps=80):
    cfg = yaml.safe_load(DECK); cfg["forcing"]["const-gravity"]["grav1"] = g
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f); f.flush(); mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(f.name))
    block = mesh.blocks[0]; block.to(torch.device("cpu")); sl = tuple(block.part((0, 0, 0), False))
    w = torch.zeros(7, 1, 1, n, dtype=torch.float64)
    w[6] = .05; w[6, ..., :n // 2] = .65                                     # vapour below / above
    w[5] = (1 - w[6]) * (.15 * MU[1] / (.85 * MU[0] + .15 * MU[1]))          # He in the dry gas
    R = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    dz = 500.; w[4] = 1e5; w[0] = w[4] / (R * T0)
    if g:                                                                     # snapy's own discrete balance
        p = 1e5 * torch.exp(torch.cumsum(g * dz / (R * T0), 0)); w[4, 0, 0] = p; w[0, 0, 0] = p / (R * T0)
        w = snapy.balance_column(w, torch.full((n,), dz, dtype=torch.float64), -g, rtol=1e-13, max_iter=2000)[0]
    w[1] = -40.
    s = mesh.initialize([{"hydro_w": torch.nn.functional.pad(w, (3, 3, 0, 0, 0, 0), mode="replicate")}])[0]
    eos = block.module("hydro.eos"); peak = 0.
    for k in range(steps):
        mesh.set_cycle(k + 1)
        for stage in range(3): mesh.forward(s, dt, stage)
        assert not mesh.check_redo(s)
        T = eos.compute("W->T", (eos.compute("U->W", (s[0]["hydro_u"].clone(),)),))[sl[1:]]
        peak = max(peak, float((T - T0)[..., n // 2 - 16:n // 2 + 16].abs().max()))
    return peak
if __name__ == "__main__":
    for g in [float(a) for a in sys.argv[1:]] or [0., -1e-6, -1e-3, -10.]:
        print(f"\ngrav1 {g:g}: peak |T-348| = {run(g):.3f} K", flush=True)
