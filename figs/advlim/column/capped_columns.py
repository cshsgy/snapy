"""Capped columns in the Jupiter day-6 start dump (Xi 1797996700): per column, the cap depth =
number of consecutive levels from the top (level 99) whose local N2 = g/T (dT/dz + g/cp) exceeds
1e-5 s^-2 (centred difference on the 3 km levels, one-sided at the ends, cp of the column's own
gas mixture, g = 22). Writes the histogram of cap depths, an index of every column with depth >= 7
(j, i, lat, lon, depth, N2 just under the cap) and the full 100-level profiles of those columns
(T, p, rho, N2, dT/dz, H2O, NH3, H2S, the five cloud fields) as a compressed npz.
Usage: python capped_columns.py <nc> <out_prefix> [N2 threshold, default 1e-5]"""
import sys, json, os
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_advlim as al
G = 22.0; MIN_DEPTH = 7
d = nc.Dataset(sys.argv[1]); out = sys.argv[2]; THR = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
x1 = np.asarray(d["x1"]); rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0])
lat = np.degrees(np.asarray(d["lat"][0])); lon = np.degrees(np.asarray(d["lon"][0]))
gases = {g: np.asarray(d[g][0]) for g in al.GASES}; clouds = {c: np.asarray(d[c][0]) for c in al.CONDENSATES if c in d.variables}
ysum = sum(gases.values()) + sum(clouds.values()); ydry = 1.0 - ysum
rmix = (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
cvg = al.CV_R_GAS * (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
T = p / (rho * rmix); cp = cvg + rmix
z = x1 - x1[0]; dTdz = np.gradient(T, z, axis=0); N2 = G / T * (dTdz + G / cp)
nk, nj, ni = T.shape
stable = N2 > THR
depth = np.zeros((nj, ni), int)
for k in range(nk - 1, -1, -1):
    still = (depth == (nk - 1 - k)) & stable[k]; depth[still] += 1
hist = {int(dd): int((depth == dd).sum()) for dd in range(0, int(depth.max()) + 1)}
sel = np.argwhere(depth >= MIN_DEPTH); ncol = len(sel)
under = np.array([N2[nk - depth[j, i] - 1, j, i] if depth[j, i] < nk else np.nan for j, i in sel])
under_mean5 = np.array([N2[max(0, nk - depth[j, i] - 5):nk - depth[j, i], j, i].mean() for j, i in sel])
index = [{"j": int(j), "i": int(i), "lat_deg": float(lat[j, i]), "lon_deg": float(lon[j, i]), "depth_levels": int(depth[j, i]), "cap_base_km": float(z[nk - depth[j, i]] / 1e3),
          "N2_under_cap": float(u), "N2_mean_5_under_cap": float(u5)} for (j, i), u, u5 in zip(sel, under, under_mean5)]
prof = {"z_km": (z / 1e3).astype(np.float64), "radius_km": (x1 / 1e3), "T": T[:, sel[:, 0], sel[:, 1]].T, "p": p[:, sel[:, 0], sel[:, 1]].T, "rho": rho[:, sel[:, 0], sel[:, 1]].T,
        "N2": N2[:, sel[:, 0], sel[:, 1]].T, "dT_dz": dTdz[:, sel[:, 0], sel[:, 1]].T, "cp": cp[:, sel[:, 0], sel[:, 1]].T, "depth": depth[sel[:, 0], sel[:, 1]], "lat_deg": lat[sel[:, 0], sel[:, 1]], "lon_deg": lon[sel[:, 0], sel[:, 1]], "j": sel[:, 0], "i": sel[:, 1]}
for g, y in gases.items(): prof[g] = y[:, sel[:, 0], sel[:, 1]].T
for c, y in clouds.items(): prof[c] = y[:, sel[:, 0], sel[:, 1]].T
np.savez_compressed(out + "_profiles.npz", **prof)
json.dump({"threshold_N2": THR, "min_depth": MIN_DEPTH, "g": G, "levels": nk, "columns": nj * ni, "histogram_depth_counts": hist, "n_selected": ncol,
           "N2_under_cap_percentiles_e-5": {q: float(np.nanpercentile(under, q) * 1e5) for q in (5, 25, 50, 75, 95)},
           "N2_mean_5_under_cap_percentiles_e-5": {q: float(np.percentile(under_mean5, q) * 1e5) for q in (5, 25, 50, 75, 95)},
           "lat_hist_10deg": {f"{b:+d}": int(((lat[sel[:, 0], sel[:, 1]] >= b) & (lat[sel[:, 0], sel[:, 1]] < b + 10)).sum()) for b in range(-90, 90, 10)},
           "index": index}, open(out + "_index.json", "w"), indent=1)
with open(out + "_histogram.csv", "w") as f:
    f.write("depth_levels,depth_km,columns,share\n")
    for dd, n in hist.items(): f.write(f"{dd},{3.008*dd:.1f},{n},{n/(nj*ni):.5f}\n")
print(f"columns {nj*ni}, depth>={MIN_DEPTH}: {ncol} ({100*ncol/(nj*ni):.2f}%)")
print("depth histogram (levels: count) for depth>=7:", {k: v for k, v in hist.items() if k >= MIN_DEPTH})
print("max depth", depth.max(), "levels =", 3.008 * depth.max(), "km")
print("N2 just under the cap (1e-5): p5/p50/p95", [round(float(np.nanpercentile(under, q) * 1e5), 2) for q in (5, 50, 95)], "; share with N2_under > 5e-6:", round(float((under > 5e-6).mean()), 3))
print("latitude bands:", {b: int(((lat[sel[:, 0], sel[:, 1]] >= b) & (lat[sel[:, 0], sel[:, 1]] < b + 10)).sum()) for b in range(-90, 90, 10)})
