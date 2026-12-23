"""Random sample of day-6 columns outside a given capped set (Xi 1797997156 step 4): N columns drawn
with a recorded seed from the columns NOT listed in <exclude_index.json>, with the same full
100-level profiles as capped_columns.py.  Usage: python sample_columns.py <nc> <exclude_index.json> <N> <seed> <out_prefix>"""
import sys, json, os
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_advlim as al
G = 22.0; THR = 1e-5
d = nc.Dataset(sys.argv[1]); excl = json.load(open(sys.argv[2])); N = int(sys.argv[3]); seed = int(sys.argv[4]); out = sys.argv[5]
x1 = np.asarray(d["x1"]); rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0])
lat = np.degrees(np.asarray(d["lat"][0])); lon = np.degrees(np.asarray(d["lon"][0]))
gases = {g: np.asarray(d[g][0]) for g in al.GASES}; clouds = {c: np.asarray(d[c][0]) for c in al.CONDENSATES if c in d.variables}
ysum = sum(gases.values()) + sum(clouds.values()); ydry = 1.0 - ysum
rmix = (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
cvg = al.CV_R_GAS * (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
T = p / (rho * rmix); cp = cvg + rmix; z = x1 - x1[0]; dTdz = np.gradient(T, z, axis=0); N2 = G / T * (dTdz + G / cp)
nk, nj, ni = T.shape
excluded = {(c["j"], c["i"]) for c in excl["index"]}
pool = [(j, i) for j in range(nj) for i in range(ni) if (j, i) not in excluded]
rng = np.random.default_rng(seed); pick = rng.choice(len(pool), size=N, replace=False); sel = np.array([pool[k] for k in sorted(pick)])
thr = float(excl.get("threshold_N2", THR)); stable = N2 > thr
depth = np.zeros((nj, ni), int)
for k in range(nk - 1, -1, -1):
    still = (depth == (nk - 1 - k)) & stable[k]; depth[still] += 1
prof = {"z_km": z / 1e3, "radius_km": x1 / 1e3, "T": T[:, sel[:, 0], sel[:, 1]].T, "p": p[:, sel[:, 0], sel[:, 1]].T, "rho": rho[:, sel[:, 0], sel[:, 1]].T, "N2": N2[:, sel[:, 0], sel[:, 1]].T,
        "dT_dz": dTdz[:, sel[:, 0], sel[:, 1]].T, "cp": cp[:, sel[:, 0], sel[:, 1]].T, "depth": depth[sel[:, 0], sel[:, 1]], "lat_deg": lat[sel[:, 0], sel[:, 1]], "lon_deg": lon[sel[:, 0], sel[:, 1]], "j": sel[:, 0], "i": sel[:, 1]}
for g, y in gases.items(): prof[g] = y[:, sel[:, 0], sel[:, 1]].T
for c, y in clouds.items(): prof[c] = y[:, sel[:, 0], sel[:, 1]].T
np.savez_compressed(out + "_profiles.npz", **prof)
json.dump({"seed": seed, "n": N, "pool_size": len(pool), "excluded_from": sys.argv[2], "threshold_N2_of_exclusion": thr, "rng": "numpy default_rng(seed).choice(pool, N, replace=False); pool = all (j,i) not in the exclusion index, row-major",
           "index": [{"j": int(j), "i": int(i), "lat_deg": float(lat[j, i]), "lon_deg": float(lon[j, i]), "depth_levels_at_threshold": int(depth[j, i])} for j, i in sel]}, open(out + "_index.json", "w"), indent=1)
print(f"sampled {N} of {len(pool)} columns outside the exclusion set, seed {seed}; depth at {thr:g}: max {depth[sel[:,0],sel[:,1]].max()}")
