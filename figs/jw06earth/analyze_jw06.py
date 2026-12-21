"""Advective and acoustic step limits on the JW06 Earth C48 flow (dry, gamma = 7/5).

Reads the hourly primitive dumps of run_jw06.py (six gnomonic-equiangle panels,
arrays [x3, x2, x1]) and computes per cell, as analyze_advlim.py did for Jupiter,
  T_h  = min(w2, w3)/|u_h|,  T_2 = w2/|u2|,  T_3 = w3/|u3|   horizontal advective
  T_v  = dz/|u1|                                            vertical advective
  T_a1 = dz/(|u1|+c), T_a2 = w2/(|u2|+c), T_a3 = w3/(|u3|+c) acoustic
with the true perpendicular face widths of the gnomonic-equiangle cell (widths()),
c = sqrt(gamma p/rho), |u_h|^2 = u2^2 + u3^2 + 2 u2 u3 cos(theta); plus the
face-normal variant (adjacent-cell averages inside a panel; seam faces excluded).
Usage: python analyze_jw06.py <run_dir> <out_dir> <hour_start> <hour_end>
"""
import glob, json, os, sys
import numpy as np

GAMMA = 1.4
N = 48
G = 3


def widths(r, alpha, beta, dalpha):
    X, Y = np.tan(alpha), np.tan(beta)
    d2 = 1.0 + X * X + Y * Y
    ha = r * (1.0 + X * X) * np.sqrt(1.0 + Y * Y) / d2 * dalpha
    hb = r * (1.0 + Y * Y) * np.sqrt(1.0 + X * X) / d2 * dalpha
    cth = -X * Y / np.sqrt((1.0 + X * X) * (1.0 + Y * Y))
    sth = np.sqrt(np.clip(1.0 - cth * cth, 0.0, 1.0))
    return ha * sth, hb * sth, cth


def load_coords(run_dir):
    c = np.load(os.path.join(run_dir, "coords.npz"))
    blocks = []
    for b in range(6):
        x1v = c[f"b{b}_x1v"][G:-G]; x1f = c[f"b{b}_x1f"][G:G + len(x1v) + 1]
        a = c[f"b{b}_x2v"][G:-G]; be = c[f"b{b}_x3v"][G:-G]
        lon = np.degrees(c[f"b{b}_lon"][G:-G, G:-G]) % 360.0; lat = np.degrees(c[f"b{b}_lat"][G:-G, G:-G])
        A = a[None, :, None]; B = be[:, None, None]; R = x1v[None, None, :]
        shp = (len(be), len(a), len(x1v))
        w2, w3, cth = widths(np.broadcast_to(R, shp), np.broadcast_to(A, shp), np.broadcast_to(B, shp), (np.pi / 2) / N)
        dz = np.broadcast_to(np.diff(x1f)[None, None, :], shp)
        il = np.arange(len(a))[None, :, None]; jl = np.arange(len(be))[:, None, None]
        dcorner = np.maximum(np.minimum(il + 0.5, N - il - 0.5), np.minimum(jl + 0.5, N - jl - 0.5))  # Chebyshev distance to the nearest corner
        dedge = np.minimum(np.minimum(il + 0.5, N - il - 0.5), np.minimum(jl + 0.5, N - jl - 0.5))    # distance to the nearest panel edge
        blocks.append(dict(face=int(c[f"b{b}_face"]), x1v=x1v, x1f=x1f, lon=lon, lat=lat, w2=w2, w3=w3, cth=cth, dz=dz,
                           dcorner=np.broadcast_to(dcorner, shp), dedge=np.broadcast_to(dedge, shp)))
    return blocks, float(c["bottom"])


def stats(T, blocks_meta, extra):
    """min / 1st pct / median over all six panels, argmin with location."""
    allv = np.concatenate([t.reshape(-1) for t in T])
    best = None
    for b, t in enumerate(T):
        idx = int(np.nanargmin(t)); v = float(t.reshape(-1)[idx])
        if best is None or v < best[0]:
            best = (v, b, np.unravel_index(idx, t.shape))
    v, b, (j, i, k) = best
    m = blocks_meta[b]; e = extra[b]
    return {"min": v, "p1": float(np.nanpercentile(allv, 1.0)), "median": float(np.nanmedian(allv)),
            "argmin": {"block": b, "panel": m["face"], "j": int(j), "i": int(i), "k": int(k),
                       "lat_deg": float(m["lat"][j, i]), "lon_deg": float(m["lon"][j, i]),
                       "p_hPa": float(e["p"][j, i, k] / 100.0), "z_km": float((m["x1v"][k] - 6371229.0) / 1e3),
                       "corner_cells": float(m["dcorner"][j, i, k]), "edge_cells": float(m["dedge"][j, i, k]),
                       "u1": float(e["u1"][j, i, k]), "u2": float(e["u2"][j, i, k]), "u3": float(e["u3"][j, i, k]),
                       "c": float(e["c"][j, i, k]), "w2_m": float(m["w2"][j, i, k]), "w3_m": float(m["w3"][j, i, k]), "dz_m": float(m["dz"][j, i, k])}}


def analyze_file(path, blocks):
    d = np.load(path); t = float(d["t"]); eps = 1e-30
    lim = {n: [] for n in ["T_h", "T_2", "T_3", "T_v", "T_a1", "T_a2", "T_a3"]}
    fl = {n: [] for n in ["T_2f", "T_3f", "T_vf", "T_a1f", "T_a2f", "T_a3f"]}
    extra = []; fextra = []; umax = 0.0; w1max = 0.0; cmin = 1e9; cmax = 0.0
    for b, m in enumerate(blocks):
        rho = d[f"b{b}_rho"]; p = d[f"b{b}_press"]; u1 = d[f"b{b}_vel1"]; u2 = d[f"b{b}_vel2"]; u3 = d[f"b{b}_vel3"]
        c = np.sqrt(GAMMA * p / rho)
        uh = np.sqrt(np.clip(u2 * u2 + u3 * u3 + 2.0 * u2 * u3 * m["cth"], 0.0, None))
        umax = max(umax, float(uh.max())); w1max = max(w1max, float(np.abs(u1).max())); cmin = min(cmin, float(c.min())); cmax = max(cmax, float(c.max()))
        lim["T_h"].append(np.minimum(m["w2"], m["w3"]) / (uh + eps)); lim["T_2"].append(m["w2"] / (np.abs(u2) + eps)); lim["T_3"].append(m["w3"] / (np.abs(u3) + eps))
        lim["T_v"].append(m["dz"] / (np.abs(u1) + eps)); lim["T_a1"].append(m["dz"] / (np.abs(u1) + c))
        lim["T_a2"].append(m["w2"] / (np.abs(u2) + c)); lim["T_a3"].append(m["w3"] / (np.abs(u3) + c))
        extra.append(dict(p=p, u1=u1, u2=u2, u3=u3, c=c))
        # face-normal: averages of adjacent cells inside the panel; index of the lower cell is kept
        av = lambda x, ax: 0.5 * (np.take(x, range(x.shape[ax] - 1), axis=ax) + np.take(x, range(1, x.shape[ax]), axis=ax))
        u2f, w2f, c2f = av(u2, 1), av(m["w2"], 1), av(c, 1)
        u3f, w3f, c3f = av(u3, 0), av(m["w3"], 0), av(c, 0)
        u1f, dzf, c1f = av(u1, 2), av(m["dz"], 2), av(c, 2)
        pad = lambda x, ax: np.concatenate([x, np.take(x, [-1], axis=ax) * 0 + np.inf], axis=ax)  # keep cell indexing
        fl["T_2f"].append(pad(w2f / (np.abs(u2f) + eps), 1)); fl["T_a2f"].append(pad(w2f / (np.abs(u2f) + c2f), 1))
        fl["T_3f"].append(pad(w3f / (np.abs(u3f) + eps), 0)); fl["T_a3f"].append(pad(w3f / (np.abs(u3f) + c3f), 0))
        fl["T_vf"].append(pad(dzf / (np.abs(u1f) + eps), 2)); fl["T_a1f"].append(pad(dzf / (np.abs(u1f) + c1f), 2))
    out = {"time": t, "hour": t / 3600.0, "max_uh": umax, "max_abs_u1": w1max, "min_c": cmin, "max_c": cmax}
    for n, T in lim.items():
        out[n] = stats(T, blocks, extra)
    for n, T in fl.items():
        out[n] = stats([np.where(np.isfinite(x), x, np.nan) for x in T], blocks, extra)
    return out


def main(run_dir, out_dir, h0, h1):
    os.makedirs(out_dir, exist_ok=True)
    blocks, bottom = load_coords(run_dir)
    files = [os.path.join(run_dir, f"prim_h{h:04d}.npz") for h in range(h0, h1 + 1)]
    files = [f for f in files if os.path.exists(f)]
    res = [analyze_file(f, blocks) for f in files]
    json.dump({"files": files, "hours": res}, open(os.path.join(out_dir, "jw06_limits.json"), "w"), indent=1)
    for r in res:
        print(f"h={r['hour']:6.1f}  max|u_h|={r['max_uh']:.1f} max|w|={r['max_abs_u1']:.3f}  " + "  ".join(f"{n}: {r[n]['min']:.0f}" for n in ["T_h", "T_2", "T_3", "T_v", "T_a2", "T_a3", "T_a1", "T_2f", "T_3f", "T_vf", "T_a2f"]))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
