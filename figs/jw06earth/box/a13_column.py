"""Area-weighted horizontal mean column of the A13 day-9 state (Xi 1797989376: the Earth-like
column for the resting-column box test).  T = p/(rho Rd), Rd = 287 J/kg/K (dry JW06 deck).
Usage: python a13_column.py <run_dir> <out_json>"""
import sys, json, os
import numpy as np
RD = 287.0; G = 9.80616; CP = 3.5 * RD
run, out = sys.argv[1:3]
c = np.load(os.path.join(run, "coords.npz")); d = np.load(os.path.join(run, "prim_h0000.npz"))
R0 = 6371342.0; z = c["b0_x1v"][3:-3] - R0; zf = c["b0_x1f"][3:-3] - R0
acc = {k: 0.0 for k in ("T", "p", "rho")}; wsum = 0.0
for b in range(6):
    al = c[f"b{b}_alpha"][3:-3, 3:-3]; be = c[f"b{b}_beta"][3:-3, 3:-3]
    w = 1.0 / (np.cos(al) ** 2 * np.cos(be) ** 2 * (1 + np.tan(al) ** 2 + np.tan(be) ** 2) ** 1.5)
    rho = d[f"b{b}_rho"]; p = d[f"b{b}_press"]; T = p / (rho * RD)
    for k, f in (("T", T), ("p", p), ("rho", rho)): acc[k] = acc[k] + np.einsum("jik,ji->k", f, w)
    wsum += w.sum()
col = {k: (v / wsum).tolist() for k, v in acc.items()}; col["z_m"] = z.tolist(); col["zf_m"] = zf.tolist(); col["t_s"] = float(d["t"])
Tm = np.array(col["T"]); dTdz = np.gradient(Tm, z); col["dT_dz_K_per_km"] = (dTdz * 1e3).tolist(); col["N2"] = (G / Tm * (dTdz + G / CP)).tolist()
# hydrostatic check of the mean column: dp/dz vs -rho g
pm = np.array(col["p"]); rm = np.array(col["rho"]); col["hydrostatic_residual"] = ((np.gradient(pm, z) + rm * G) / (rm * G)).tolist()
json.dump(col, open(out, "w"), indent=1)
print(f"t={col['t_s']:.0f}s  levels {len(z)}  dz {z[1]-z[0]:.1f} m  top face {zf[-1]:.0f} m")
print("lev  z_km    p_Pa      T_K     rho    dT/dz  N2(e-4) hyd.res")
for k in range(len(z) - 1, -1, -1): print(f"{k:3d} {z[k]/1e3:6.2f} {pm[k]:9.1f} {Tm[k]:7.2f} {rm[k]:7.4f} {dTdz[k]*1e3:6.2f} {col['N2'][k]*1e4:7.3f} {col['hydrostatic_residual'][k]:+.3f}")
