"""Rebuild the box start column from the A13 mean T(z) with discrete hydrostatic balance on the
box grid (Xi 1797989766 point 1): p at the bottom face is integrated downward from the mean
column's surface pressure, then face to face with the layer-mean temperature,
p_f[k+1] = p_f[k] exp(-g dz / (Rd T_k)), cell-centre p = sqrt(p_f[k] p_f[k+1]) and
rho = p/(Rd T).  Two forms: "exp" (above) and "lin", where the cell-centred finite difference is exact:
p_f[k+1] (1 + g dz/(2 Rd T_k)) = p_f[k] (1 - g dz/(2 Rd T_k)), p = (p_f[k] + p_f[k+1])/2.
Usage: python rebalance.py a13_day9_column.json out.json [exp|lin]"""
import json, sys
import numpy as np
RD = 287.0; G = 9.80616
col = json.load(open(sys.argv[1])); z = np.array(col["z_m"]); zf = np.array(col["zf_m"]); T = np.array(col["T"]); p = np.array(col["p"])
nk = len(z); dz = zf[1:] - zf[:-1]
# surface pressure: extrapolate the mean column's lowest cell to the bottom face with its own T
pf = np.zeros(nk + 1); pf[0] = p[0] * np.exp(G * (z[0] - zf[0]) / (RD * T[0]))
form = sys.argv[3] if len(sys.argv) > 3 else "exp"
for k in range(nk):
    a = G * dz[k] / (2 * RD * T[k])
    pf[k + 1] = pf[k] * np.exp(-2 * a) if form == "exp" else pf[k] * (1 - a) / (1 + a)
pc = np.sqrt(pf[:-1] * pf[1:]) if form == "exp" else 0.5 * (pf[:-1] + pf[1:]); rho = pc / (RD * T)
out = dict(col); out.update(p=pc.tolist(), rho=rho.tolist(), p_face=pf.tolist(), note=f"p rebuilt hydrostatically ({form} form) from the mean T column on the box grid; T unchanged")
out["hydrostatic_residual_rebuilt"] = (((pf[1:] - pf[:-1]) / dz + rho * G) / (rho * G)).tolist()
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("lev   z_km     p_old     p_new   dp/p    rho_new  face-residual")
for k in range(nk - 1, -1, -1): print(f"{k:3d} {z[k]/1e3:6.2f} {p[k]:9.1f} {pc[k]:9.1f} {100*(pc[k]/p[k]-1):+6.2f}% {rho[k]:8.5f} {out['hydrostatic_residual_rebuilt'][k]:+.1e}")
