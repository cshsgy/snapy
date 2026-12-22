"""Step-1 numbers for the advective-limit design round (Xi 1797980722.388159):
cells ranked by advective rate (speed over the local cell width, snapy's own
per-direction form, hydro.cpp step_dt), horizontal and vertical separately, on
the 25 hourly snapshots of the A12 run (moist Jupiter C48x100, FP64, cfl 0.45,
one day from the day-6 control dump).  Reports per snapshot: the binding cell,
Courant-1 time and allowed step, the step with the fastest 0.01/0.1/1 % of
cells excluded, with 1-, 2-, 4-cell panel-corner bands excluded (cell counts
given), counts of cells within 10/20/50 % of the maximum rate, the width
attribution (binding width over the level median), the Courant numbers at the
run's 412 s step, and the comparison with the solver-logged dt_x1 (DIAG every
cycle).  Usage: python step1_advlim.py <run_dir> <out_dir>"""
import glob, json, os, sys
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_advlim as al

DT_RUN = 412.0; CFL_H = 0.45; CFL_V = 1.0
PCTS = (0.01, 0.1, 1.0); BANDS = (1, 2, 4); NEAR = (0.9, 0.8, 0.5)

def level_median(w):
    return np.median(w.reshape(w.shape[0], -1), axis=1)[:, None, None]

def describe(T, rate, k, j, i, lat, lon, p, x1, x1f, dcorner, wbind, wmed):
    return {"k": int(k), "p_bar": float(p[k, j, i] / 1e5), "z_km": float((x1[k] - x1f[0]) / 1e3),
            "lat_deg": float(lat[j, i]), "lon_deg": float(lon[j, i]), "panel_tile": int(j // al.NPANEL) * 3 + int(i // al.NPANEL),
            "corner_dist_cells": float(dcorner[j, i]), "T_s": float(T[k, j, i]), "width_m": float(wbind), "width_over_level_median": float(wbind / wmed)}

def analyze(path):
    d = nc.Dataset(path); t = float(d["time"][0])
    x1 = np.asarray(d["x1"][:]); x1f = np.asarray(d["x1f"][:]); x2 = np.asarray(d["x2"][:]); x3 = np.asarray(d["x3"][:])
    lon = np.degrees(np.asarray(d["lon"][0])); lat = np.degrees(np.asarray(d["lat"][0]))
    u1 = np.asarray(d["vel1"][0]); u2 = np.asarray(d["vel2"][0]); u3 = np.asarray(d["vel3"][0])
    dal = (np.pi / 2) / al.NPANEL
    loc = lambda a: (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    alpha = loc(x2)[None, :] * np.ones((len(x3), 1)); beta = loc(x3)[:, None] * np.ones((1, len(x2)))
    shp = u1.shape
    R3 = np.broadcast_to(x1[:, None, None], shp); A3 = np.broadcast_to(alpha[None], shp); B3 = np.broadcast_to(beta[None], shp)
    w2, w3, _ = al.widths(R3, A3, B3, dal)
    dz = np.broadcast_to(np.diff(x1f)[:, None, None], shp)
    c, p = al.sound_speed(d, None)
    eps = 1e-30
    r2 = np.abs(u2) / w2; r3 = np.abs(u3) / w3; rh = np.maximum(r2, r3)        # horizontal rate, per direction, larger one
    rv = np.abs(u1) / dz                                                         # vertical rate
    ra = np.maximum((np.abs(u2) + c) / w2, (np.abs(u3) + c) / w3)                # horizontal acoustic rate
    il = (np.arange(len(x2)) % al.NPANEL)[None, :]; jl = (np.arange(len(x3)) % al.NPANEL)[:, None]
    dc2 = np.minimum(il + 0.5, al.NPANEL - il - 0.5); dc3 = np.minimum(jl + 0.5, al.NPANEL - jl - 0.5)
    dcorner = np.maximum(dc2, dc3)                                               # Chebyshev distance to the nearest panel corner, cells
    wh = np.where(r2 >= r3, w2, w3)
    out = {"time": t, "cells": int(rh.size)}
    for name, rate, cfl, wid in (("horizontal", rh, CFL_H, wh), ("vertical", rv, CFL_V, dz)):
        T = 1.0 / (rate + eps)
        flat = rate.reshape(-1); idx = int(np.argmax(flat)); k, j, i = np.unravel_index(idx, shp)
        wmed = level_median(wid)[k, 0, 0]
        rec = {"binding": describe(T, rate, k, j, i, lat, lon, p, x1, x1f, dcorner, wid[k, j, i], wmed)}
        rec["binding"].update({"u1": float(u1[k, j, i]), "u2": float(u2[k, j, i]), "u3": float(u3[k, j, i]),
                               "courant_h_at_412": float(DT_RUN * rh[k, j, i]), "courant_v_at_412": float(DT_RUN * rv[k, j, i])})
        rec["T_min_s"] = float(T[k, j, i]); rec["allowed_step_s"] = float(cfl * T[k, j, i]); rec["x_control"] = float(cfl * T[k, j, i] / DT_RUN)
        # equal-width check: rate with the level-median width instead of the local width
        req = rate * wid / level_median(wid)
        rec["T_min_equal_widths_s"] = float(1.0 / req.max())
        # exclusions by rate percentile
        rec["excluded"] = {}
        for pc in PCTS:
            thr = np.percentile(flat, 100.0 - pc)
            rec["excluded"][f"fastest_{pc}pct"] = {"cells": int((flat > thr).sum()), "T_s": float(1.0 / thr), "allowed_step_s": float(cfl / thr)}
        for b in BANDS:
            keep = np.broadcast_to((dcorner >= b)[None], shp)
            rmax = rate[keep].max(); n_rm = int((~keep).sum())
            rec["excluded"][f"corner_band_{b}"] = {"cells": n_rm, "T_s": float(1.0 / rmax), "allowed_step_s": float(cfl / rmax)}
        keep = np.ones(shp, bool); keep[-5:] = False
        rec["excluded"]["top_5_levels"] = {"cells": int((~keep).sum()), "T_s": float(1.0 / rate[keep].max()), "allowed_step_s": float(cfl / rate[keep].max())}
        rec["near_max_counts"] = {f"within_{int(round((1-f)*100))}pct": int((flat >= f * flat[idx]).sum()) for f in NEAR}
        # level / corner spread of the cells within 10 %
        sel = rate >= 0.9 * flat[idx]; ks, js, is_ = np.nonzero(sel)
        rec["within_10pct_levels"] = [int(ks.min()), int(ks.max())]; rec["within_10pct_corner_dist_min"] = float(dcorner[js, is_].min())
        rec["within_10pct_lat_range"] = [float(lat[js, is_].min()), float(lat[js, is_].max())]
        out[name] = rec
    # acoustic, for the table
    out["acoustic_h"] = {"T_min_s": float(1.0 / ra.max()), "allowed_step_s": float(CFL_H / ra.max())}
    kh = out["horizontal"]["binding"]; kv = out["vertical"]["binding"]
    out["horizontal"]["binding"]["courant_v_here"] = float(DT_RUN * rv.reshape(-1)[np.ravel_multi_index((kh["k"],), (shp[0],))] if False else 0.0)
    d.close(); return out

def main(run_dir, out_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "deck.out0.*.nc")))
    res = []
    for f in files:
        r = analyze(f); res.append(r)
        h, v = r["horizontal"], r["vertical"]
        print(f"t={r['time']/3600:5.1f}h  H: T {h['T_min_s']:.0f} step {h['allowed_step_s']:.0f} k{h['binding']['k']} {h['binding']['p_bar']:.2f}bar lat {h['binding']['lat_deg']:.1f} corner {h['binding']['corner_dist_cells']:.1f} w/med {h['binding']['width_over_level_median']:.2f}"
              f" | V: T {v['T_min_s']:.0f} k{v['binding']['k']} {v['binding']['p_bar']:.2f}bar lat {v['binding']['lat_deg']:.1f} corner {v['binding']['corner_dist_cells']:.1f} |w| {abs(v['binding']['u1']):.2f}"
              f" bands {v['excluded']['corner_band_1']['T_s']:.0f}/{v['excluded']['corner_band_2']['T_s']:.0f}/{v['excluded']['corner_band_4']['T_s']:.0f} pct {v['excluded']['fastest_0.01pct']['T_s']:.0f}/{v['excluded']['fastest_0.1pct']['T_s']:.0f}/{v['excluded']['fastest_1.0pct']['T_s']:.0f}", flush=True)
    diag = al.parse_diag(os.path.join(run_dir, "run.log"))
    # logged dt_x1 minimum within each hour vs the snapshot value at the hour's start
    comp = []
    for n, r in enumerate(res):
        t0 = r["time"]; t1 = t0 + 3600.0
        seg = [dg for dg in diag if t0 <= dg["t"] < t1]
        comp.append({"hour": n, "snapshot_T_v": r["vertical"]["T_min_s"], "logged_dt_x1_min": min(dg["dt_x1"] for dg in seg) if seg else None,
                     "logged_dt_x1_max": max(dg["dt_x1"] for dg in seg) if seg else None, "cycles": len(seg),
                     "logged_dt_x2_over_cfl": (min(dg["dt_x2"] for dg in seg) / CFL_H) if seg else None})
    json.dump({"files": files, "hours": res, "logged_vs_snapshot": comp}, open(os.path.join(out_dir, "step1.json"), "w"), indent=1)
    for cmp_ in comp: print(cmp_, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
