"""R2(7): wall time of the g=0 explicit run, closure off vs on, 5 repeats each, 1-D (nx2=1) and 2-D slab (nx2=64, periodic).
Reports the median per-step time. Same package for both arms (pkg_ct1, key in the deck)."""
import sys, time, tempfile, torch, yaml, snapy, statistics
sys.argv = [sys.argv[0]]
import explicit as E
RU, MU = E.RU, E.MU
def run(ct, nx2, n=384, T0=348., dt=0.3125, steps=80):
    cfg = yaml.safe_load(E.DECK); cfg["forcing"]["const-gravity"]["grav1"] = 0.; cfg["geometry"]["cells"]["nx2"] = nx2
    if ct: cfg["dynamics"]["reconstruct"]["vertical"]["consistent-temperature"] = True
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f); f.flush(); mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(f.name))
    block = mesh.blocks[0]; block.to(torch.device("cpu"))
    w = torch.zeros(7, 1, nx2, n, dtype=torch.float64)
    w[6] = .05; w[6, ..., :n // 2] = .65
    w[5] = (1 - w[6]) * (.15 * MU[1] / (.85 * MU[0] + .15 * MU[1]))
    R = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0]
    w[4] = 1e5; w[0] = w[4] / (R * T0); w[1] = -40.
    ng = 3; pad = (ng, ng, ng if nx2 > 1 else 0, ng if nx2 > 1 else 0, 0, 0)
    s = mesh.initialize([{"hydro_w": torch.nn.functional.pad(w, pad, mode="replicate")}])[0]
    t0 = time.perf_counter()
    for k in range(steps):
        mesh.set_cycle(k + 1)
        for stage in range(3): mesh.forward(s, dt, stage)
    return (time.perf_counter() - t0) / steps
for nx2 in (1, 64):
    for ct in (False, True, False, True):
        ts = [run(ct, nx2) for _ in range(5)]
        print(f"TIMING nx2={nx2} closure={'on' if ct else 'off'}: median {statistics.median(ts)*1e3:.2f} ms/step  all {[round(t*1e3,2) for t in ts]}", flush=True)
