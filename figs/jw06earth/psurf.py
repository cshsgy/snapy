"""Hourly global minimum of the lowest-level pressure reduced hydrostatically to the analytic JW06
surface z_s(lat) = Phi_s/g (eq. 7 of JW06 at eta = 1): p_s = p exp(g (z - z_s)/(R T)), T from the
lowest level. At rest this is 1000 hPa everywhere, so the curve matches the paper's ps_min.
Usage: python psurf.py <run_dir> <out_json>"""
import glob, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jw06_shipped as jw06
run_dir, out = sys.argv[1:3]
RD = 8.314462618 / 0.02896; G = 3
c = np.load(f"{run_dir}/coords.npz")
rows = []
for f in sorted(glob.glob(f"{run_dir}/prim_h????.npz")):
    d = np.load(f); best = None
    for b in range(6):
        lat = c[f"b{b}_lat"][G:-G, G:-G]; lon = np.degrees(c[f"b{b}_lon"][G:-G, G:-G]) % 360
        latt = torch.tensor(lat, dtype=torch.float64)
        a, bb = jw06.latitude_terms(latt)
        zs = (jw06.geopotential(torch.ones_like(latt), a, bb) / jw06.G).numpy()
        z = float(c[f"b{b}_x1v"][G] - jw06.A)
        p = d[f"b{b}_press"][:, :, 0]; T = p / (d[f"b{b}_rho"][:, :, 0] * RD)
        ps = p * np.exp(jw06.G * (z - zs) / (RD * T))
        idx = np.unravel_index(np.argmin(ps), ps.shape); v = float(ps[idx])
        if best is None or v < best[0]:
            best = (v, b, float(np.degrees(lat[idx])), float(lon[idx]))
    rows.append(dict(hour=float(d["t"]) / 3600.0, ps_min_hPa=best[0] / 100.0, block=best[1], lat=best[2], lon=best[3]))
json.dump(rows, open(out, "w"), indent=1)
for r in rows[::6]:
    print(f"day {r['hour']/24:5.2f}  ps_min {r['ps_min_hPa']:7.2f} hPa  lat {r['lat']:6.1f} lon {r['lon']:6.1f}")
