"""Xinyue's part-1 moving cases with the closure off/on (extra evidence, not part of the gate choice).
usage: python xmoving.py <on|off>
contrasts 0.65/0.80/0.90 over 0.05, wind -40 and +40 m/s, g 0 / -0.001 / -10, 384 x 500 m, 160 x 0.3125 s (50 s),
peak |T-348| over all steps in the 32 middle layers (same measure as Jiheng's pair). main + fix package (pkg_ct2)."""
import sys, tempfile, torch, yaml, snapy
mode = sys.argv[1]; sys.argv = [sys.argv[0]]
import explicit as E
RU, MU = E.RU, E.MU
def run(yb, g, wind, n=384, T0=348., dt=0.3125, steps=160):
    cfg = yaml.safe_load(E.DECK); cfg["forcing"]["const-gravity"]["grav1"] = g
    if mode == "on": cfg["dynamics"]["reconstruct"]["vertical"]["consistent-temperature"] = True
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f); f.flush(); mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(f.name))
    block = mesh.blocks[0]; block.to(torch.device("cpu")); sl = tuple(block.part((0, 0, 0), False))
    w = torch.zeros(7, 1, 1, n, dtype=torch.float64)
    w[6] = .05; w[6, ..., :n // 2] = yb
    w[5] = (1 - w[6]) * (.15 * MU[1] / (.85 * MU[0] + .15 * MU[1]))
    R = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    dz = 500.; w[4] = 1e5; w[0] = w[4] / (R * T0)
    if g:
        p = 1e5 * torch.exp(torch.cumsum(g * dz / (R * T0), 0)); w[4, 0, 0] = p; w[0, 0, 0] = p / (R * T0)
        w = snapy.balance_column(w, torch.full((n,), dz, dtype=torch.float64), -g, rtol=1e-13, max_iter=2000)[0]
    w[1] = wind
    s = mesh.initialize([{"hydro_w": torch.nn.functional.pad(w, (3, 3, 0, 0, 0, 0), mode="replicate")}])[0]
    eos = block.module("hydro.eos"); peak = 0.; redo = 0
    for k in range(steps):
        mesh.set_cycle(k + 1)
        for stage in range(3): mesh.forward(s, dt, stage)
        if mesh.check_redo(s): redo += 1
        T = eos.compute("W->T", (eos.compute("U->W", (s[0]["hydro_u"].clone(),)),))[sl[1:]]
        if not torch.isfinite(T).all(): return float("inf"), redo
        peak = max(peak, float((T - T0)[..., n // 2 - 16:n // 2 + 16].abs().max()))
    return peak, redo
for yb in (.65, .80, .90):
    for g in (0., -0.001, -10.):
        for wind in (-40., 40.):
            try: pk, redo = run(yb, g, wind); print(f"XMOV_{mode} {yb}/0.05 g={g:g} wind={wind:+g}: peak|T-348|={pk:.4e} K redo={redo}", flush=True)
            except Exception as e: print(f"XMOV_{mode} {yb}/0.05 g={g:g} wind={wind:+g}: EXCEPTION {type(e).__name__}: {str(e)[:160]}", flush=True)
