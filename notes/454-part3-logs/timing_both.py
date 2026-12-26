"""R2(7): wall time of the g=0 explicit run, closure off vs on, 5 repeats each, 1-D (nx2=1) and 2-D slab (nx2=64, periodic).
Both keys (vertical and horizontal) are set in the on arm. Same package for both arms; the off arm (key absent from the deck)
is the baseline and is bit for bit the main code (parity test). The START line prints the package path and its build record."""
import sys, os, time, tempfile, torch, yaml, snapy, statistics
_pkg = os.path.dirname(os.path.dirname(os.path.abspath(snapy.__file__)))
_rec = open(os.path.join(_pkg, "SNAPY_BUILD")).read().strip() if os.path.exists(os.path.join(_pkg, "SNAPY_BUILD")) else "no SNAPY_BUILD record"
print(f"START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} load={open('/proc/loadavg').read().split()[0]} package={os.path.basename(_pkg)} build: {_rec}; baseline = the same package with the key off", flush=True)
sys.argv = [sys.argv[0]]
import explicit as E
RU, MU = E.RU, E.MU
def run(ct, nx2, n=384, T0=348., dt=0.3125, steps=80):
    cfg = yaml.safe_load(E.DECK); cfg["forcing"]["const-gravity"]["grav1"] = 0.; cfg["geometry"]["cells"]["nx2"] = nx2
    if ct:
        for d in ("vertical", "horizontal"): cfg["dynamics"]["reconstruct"][d]["consistent-temperature"] = True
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
        print(f"TIMING_BOTH nx2={nx2} closure={'on' if ct else 'off'}: median {statistics.median(ts)*1e3:.2f} ms/step  all {[round(t*1e3,2) for t in ts]}", flush=True)
print(f"END {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} load={open('/proc/loadavg').read().split()[0]}", flush=True)
