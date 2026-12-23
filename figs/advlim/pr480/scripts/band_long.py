#!/usr/bin/env python3
"""#480: the band case of tests/test_acoustic_filter_rest.py run long on CUDA, filter on (cfl 1.5) or off (own cfl), reporting the
test's own per-band rms of w at the watched steps, to show whether the slow growth over steps 192-300 is a start-up transient.
  python band_long.py --snapy <tree> --filter on --steps 2000 --watch 20,192,300,1000,2000 --device cuda --out x.json"""
import argparse, os, sys, json, tempfile, math
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True); ap.add_argument("--filter", choices=["on", "off"], required=True)
ap.add_argument("--cfl", type=float, default=None); ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--watch", default="20,192,300,1000,2000"); ap.add_argument("--device", default="cuda"); ap.add_argument("--out")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.snapy, "tests"))
import yaml
import test_acoustic_filter_rest as T
os.environ.update(DEVICE=a.device, DEVICE_ID="0")
orig = T.MeshOptions; FLAG = a.filter == "on"; CFL = a.cfl if a.cfl is not None else (1.5 if FLAG else 0.5)
class MO:
    @staticmethod
    def from_yaml(path):
        cfg = yaml.safe_load(open(path)); cfg["dynamics"]["acoustic-filter"] = FLAG; cfg["integration"]["cfl"] = CFL
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(cfg, f); p = f.name
        try: return orig.from_yaml(p)
        finally: os.unlink(p)
T.MeshOptions = MO
watch = tuple(int(x) for x in a.watch.split(","))
w = T.run(48, a.steps, watch, a.device, column=(T.P, T.RHO))
rates = {}
ws = sorted(k for k in w if k >= 192)
for b in ("2-2.5", "2.5-4", "4-6"):
    for s0, s1 in zip(ws[:-1], ws[1:]):
        r = (w[s1][b] / w[s0][b]) ** (1.0 / (s1 - s0)) - 1.0
        rates[f"{b} {s0}-{s1}"] = 100.0 * r
res = {"filter": a.filter, "cfl": CFL, "device": a.device, "steps": a.steps, "w": {str(k): v for k, v in w.items()}, "rate_pct_per_step": rates}
if a.out: json.dump(res, open(a.out, "w"), indent=1)
print("BANDLONG", json.dumps({"filter": a.filter, "cfl": CFL, "steps": a.steps,
      "w_2_2.5": {str(k): f"{w[k]['2-2.5']:.3e}" for k in sorted(w)}, "w_2.5_4": {str(k): f"{w[k]['2.5-4']:.3e}" for k in sorted(w)},
      "rates": {k: f"{v:.3f}" for k, v in rates.items()}}))
