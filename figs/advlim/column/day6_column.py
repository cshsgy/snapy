"""Area-weighted mean column of a Jupiter dump (Jiheng 1797989297): T, p, rho, gas mass
fractions, cloud mass fractions at every level; dT/dz, the dry-adiabatic lapse g/cp of the
mean gas mixture and N^2 = g/T (dT/dz + g/cp); T by 10-degree latitude band.
Area weights: gnomonic-equiangle cell area 1/(cos^2 a cos^2 b (1+tan^2 a+tan^2 b)^1.5).
Usage: python day6_column.py <nc> <out_prefix>"""
import os, sys, json
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # analyze_advlim.py lives in figs/advlim
import analyze_advlim as al
G = 22.0
d = nc.Dataset(sys.argv[1]); out = sys.argv[2]
x1 = np.asarray(d["x1"]); x2 = np.asarray(d["x2"]); x3 = np.asarray(d["x3"]); t = float(d["time"][0])
rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0]); lat = np.degrees(np.asarray(d["lat"][0]))
def local(a): return (np.asarray(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4
al2 = local(x2)[None, :] * np.ones((len(x3), 1)); be = local(x3)[:, None] * np.ones((1, len(x2)))
wgt = 1.0 / (np.cos(al2) ** 2 * np.cos(be) ** 2 * (1 + np.tan(al2) ** 2 + np.tan(be) ** 2) ** 1.5); wgt /= wgt.sum()
gases = {g: np.asarray(d[g][0]) for g in al.GASES}; clouds = {c: np.asarray(d[c][0]) for c in al.CONDENSATES if c in d.variables}
ysum = sum(gases.values()) + sum(clouds.values()); ydry = 1.0 - ysum
rmix = ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())           # gas constant of the gas phase per total mass
ygas = ydry + sum(gases.values())
cvg = al.CV_R_GAS * (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items()))
rmix *= al.RU * 1e3; cvg *= al.RU * 1e3
T = p / (rho * rmix)                                                                      # ideal-moist: p = rho * R_mix * T with condensates carrying no pressure
cp = cvg + rmix                                                                           # per kg of total mass (gas heat capacity)
def hmean(f): return np.einsum("kji,ji->k", f, wgt)
col = {"t_s": t, "z_km": ((x1 - x1[0]) / 1e3).tolist(), "radius_km": (x1 / 1e3).tolist(), "T": hmean(T).tolist(), "p_Pa": hmean(p).tolist(), "rho": hmean(rho).tolist()}
for g, y in gases.items(): col[g] = hmean(y).tolist()
for c, y in clouds.items(): col[c] = hmean(y).tolist()
Tm = np.array(col["T"]); z = x1 - x1[0]; dTdz = np.gradient(Tm, z)
gam = G / hmean(cp); col["dT_dz_K_per_km"] = (dTdz * 1e3).tolist(); col["dry_adiabat_K_per_km"] = (gam * 1e3).tolist()
col["N2_s-2"] = (G / Tm * (dTdz + gam)).tolist()
bands = list(range(-90, 90, 10)); Tb = {}
for b0 in bands:
    m = (lat >= b0) & (lat < b0 + 10); w = wgt * m
    Tb[f"{b0:+d}..{b0+10:+d}"] = (np.einsum("kji,ji->k", T, w) / w.sum()).tolist() if w.sum() > 0 else None
col["T_by_lat_band"] = Tb
json.dump(col, open(out + ".json", "w"), indent=1)
with open(out + ".csv", "w") as f:
    keys = ["z_km", "p_Pa", "T", "rho", "dT_dz_K_per_km", "dry_adiabat_K_per_km", "N2_s-2"] + list(gases) + list(clouds)
    f.write("level," + ",".join(keys) + "\n")
    for k in range(len(x1)): f.write(f"{k}," + ",".join(f"{col[q][k]:.6g}" for q in keys) + "\n")
with open(out + "_latbands.csv", "w") as f:
    f.write("level,z_km," + ",".join(Tb) + "\n")
    for k in range(len(x1)): f.write(f"{k},{col['z_km'][k]:.3f}," + ",".join(f"{v[k]:.3f}" if v else "nan" for v in Tb.values()) + "\n")
print(f"t={t:.0f}s  levels {len(x1)}  weights sum {wgt.sum():.3f}")
print("lev   z_km    p_bar     T_K   dT/dz  G_d   N2(e-5)   H2O      NH3      H2O(l)   NH3(s)")
for k in range(len(x1) - 1, 59, -1):
    print(f"{k:3d} {col['z_km'][k]:7.1f} {col['p_Pa'][k]/1e5:8.3f} {col['T'][k]:7.2f} {col['dT_dz_K_per_km'][k]:6.2f} {col['dry_adiabat_K_per_km'][k]:5.2f} {col['N2_s-2'][k]*1e5:8.3f}  {col['H2O'][k]:.2e} {col['NH3'][k]:.2e} {col.get('H2O(l)',[0]*200)[k]:.1e} {col.get('NH3(s)',[0]*200)[k]:.1e}")
