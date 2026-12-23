"""All 13,824 day-6 columns of the A12 start dump in one set (Jiheng 1797998951): the same
100-level profiles as capped_columns.py (T, p, rho, N2, dT/dz, cp, gases, clouds), ordered so that
the 5,494 columns of the 0.5e-5 capped set keep their row indices from day6_capped_thr05_profiles.npz
(rows 0-5493, same order), followed by the remaining 8,330 columns in row-major (j, i) order.
Every row carries j, i, panel_tile (j // 48 * 3 + i // 48), lat, lon and the cap depth at both
thresholds.  Usage: python full_columns.py <nc> <thr05_index.json> <thr1e5_index.json> <out_prefix>"""
import sys, json, os
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_advlim as al
G = 22.0; NP = 48
d = nc.Dataset(sys.argv[1]); idx05 = json.load(open(sys.argv[2]))["index"]; idx1 = {(c["j"], c["i"]): c["depth_levels"] for c in json.load(open(sys.argv[3]))["index"]}; out = sys.argv[4]
x1 = np.asarray(d["x1"]); rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0])
lat = np.degrees(np.asarray(d["lat"][0])); lon = np.degrees(np.asarray(d["lon"][0]))
gases = {g: np.asarray(d[g][0]) for g in al.GASES}; clouds = {c: np.asarray(d[c][0]) for c in al.CONDENSATES if c in d.variables}
ysum = sum(gases.values()) + sum(clouds.values()); ydry = 1.0 - ysum
rmix = (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
cvg = al.CV_R_GAS * (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
T = p / (rho * rmix); cp = cvg + rmix; z = x1 - x1[0]; dTdz = np.gradient(T, z, axis=0); N2 = G / T * (dTdz + G / cp)
nk, nj, ni = T.shape
first = [(c["j"], c["i"]) for c in idx05]; depth05 = {(c["j"], c["i"]): c["depth_levels"] for c in idx05}
rest = [(j, i) for j in range(nj) for i in range(ni) if (j, i) not in depth05]
order = np.array(first + rest); assert len(order) == nj * ni
J, I = order[:, 0], order[:, 1]
prof = {"z_km": z / 1e3, "radius_km": x1 / 1e3, "T": T[:, J, I].T, "p": p[:, J, I].T, "rho": rho[:, J, I].T, "N2": N2[:, J, I].T, "dT_dz": dTdz[:, J, I].T, "cp": cp[:, J, I].T,
        "j": J, "i": I, "panel_tile": J // NP * 3 + I // NP, "lat_deg": lat[J, I], "lon_deg": lon[J, I],
        "depth_thr05": np.array([depth05.get((j, i), -1) for j, i in order]), "depth_thr1e5": np.array([idx1.get((j, i), 0) for j, i in order])}
for g, y in gases.items(): prof[g] = y[:, J, I].T
for c, y in clouds.items(): prof[c] = y[:, J, I].T
np.savez_compressed(out + "_profiles.npz", **prof)
with open(out + "_index.csv", "w") as f:
    f.write("row,j,i,panel_tile,lat_deg,lon_deg,depth_thr05,depth_thr1e5\n")
    for r, (j, i) in enumerate(order): f.write(f"{r},{j},{i},{j // NP * 3 + i // NP},{lat[j, i]:.4f},{lon[j, i]:.4f},{depth05.get((j, i), -1)},{idx1.get((j, i), 0)}\n")
print(f"rows {len(order)}: first {len(first)} = the 0.5e-5 set in its order, then {len(rest)} in row-major order; depth_thr05 = -1 for rows outside that set (compute from N2 if needed)")
