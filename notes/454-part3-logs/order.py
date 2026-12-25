"""Smooth-profile order test for the consistent-temperature closure (Xinyue's 4 -> 2 report, 1798236189).
Explicit scheme, g = 0, closed column; a smooth vapour profile y(z) = 0.35 + 0.30 sin(2 pi z / L) (never flat, so the
closure acts at every face above the speed gate) and a smooth temperature T(z) = 348 + 20 sin(2 pi z / L + 1), uniform
p = 1e5 Pa, uniform wind -40 m/s; run for 10 s (400 m of travel) with dt = 0.3125 s * (500/dz); error = L1 and Linf of
rho and T against the exactly translated initial profile (periodic translation; the 32 middle layers of a 192 km column,
far from the walls). Cells 192, 384, 768, 1536; closure off / on; orders from successive ratios.
usage: python order.py <on|off>"""
import sys, math, tempfile, torch, yaml, snapy
mode = sys.argv[1]; sys.argv = [sys.argv[0]]
import explicit as E
RU, MU = E.RU, E.MU
L = 192000.; T_END = 10.; WIND = -40.
def profiles(z):
    y = 0.35 + 0.30 * torch.sin(2 * math.pi * z / L)
    T = 348. + 20. * torch.sin(2 * math.pi * z / L + 1.)
    return y, T
def run(n):
    cfg = yaml.safe_load(E.DECK); cfg["geometry"]["cells"]["nx1"] = n; cfg["forcing"]["const-gravity"]["grav1"] = 0.
    if mode == "on": cfg["dynamics"]["reconstruct"]["vertical"]["consistent-temperature"] = True
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f); f.flush(); mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(f.name))
    block = mesh.blocks[0]; block.to(torch.device("cpu")); sl = tuple(block.part((0, 0, 0), False))
    dz = L / n; z = (torch.arange(n, dtype=torch.float64) + 0.5) * dz
    y, T = profiles(z)
    w = torch.zeros(7, 1, 1, n, dtype=torch.float64)
    w[6] = y; w[5] = (1 - y) * (.15 * MU[1] / (.85 * MU[0] + .15 * MU[1]))
    R = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    w[4] = 1e5; w[0] = w[4] / (R * T); w[1] = WIND
    s = mesh.initialize([{"hydro_w": torch.nn.functional.pad(w, (3, 3, 0, 0, 0, 0), mode="replicate")}])[0]
    eos = block.module("hydro.eos"); dt = 0.3125 * (dz / 500.); steps = int(round(T_END / dt))
    for k in range(steps):
        mesh.set_cycle(k + 1)
        for stage in range(3): mesh.forward(s, dt, stage)
        assert not mesh.check_redo(s)
    wn = eos.compute("U->W", (s[0]["hydro_u"].clone(),)); Tn = eos.compute("W->T", (wn,))[sl[1:]][0, 0]; rhon = wn[0][sl[1:]][0, 0]
    ye, Te = profiles(z - WIND * steps * dt)       # exact: profile translated by the wind
    he = (1 - ye) * (.15 * MU[1] / (.85 * MU[0] + .15 * MU[1])); Re = (RU / MU * torch.stack((1 - he - ye, he, ye), -1)).sum(-1)
    rhoe = 1e5 / (Re * Te)
    mid = slice(n // 2 - n // 12, n // 2 + n // 12)   # middle sixth of the column, away from the walls
    return (float((rhon - rhoe)[mid].abs().mean()), float((rhon - rhoe)[mid].abs().max()), float((Tn - Te)[mid].abs().mean()), float((Tn - Te)[mid].abs().max()))
prev = None
for n in (192, 384, 768, 1536):
    e = run(n)
    ords = "" if prev is None else "  orders L1rho %.2f Linfrho %.2f L1T %.2f LinfT %.2f" % tuple(math.log2(p / c) if c > 0 else float('nan') for p, c in zip(prev, e))
    print(f"ORDER_{mode} n={n}: L1 rho {e[0]:.3e} Linf rho {e[1]:.3e} L1 T {e[2]:.3e} K Linf T {e[3]:.3e} K{ords}", flush=True); prev = e
