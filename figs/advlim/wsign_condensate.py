"""Largest |w| of each sign per A12 snapshot, with the precipitating-condensate
mass fraction in those cells, and the share of the fastest 0.1 % / 1 % of cells
(by |w|/dz) that hold precipitating condensate (H2O(l,p) + NH3(s,p) + NH4SH(s,p)).
Usage: python wsign_condensate.py <run_dir> <out_dir>"""
import glob, json, os, sys
import numpy as np, netCDF4 as nc
PRECIP = ["H2O_l_p_", "NH3_s_p_", "NH4SH_s_p_"]; CLOUD = ["H2O_l_", "NH3_s_", "NH4SH_s_"]
THR = (1e-12, 1e-8)
def one(path):
    d = nc.Dataset(path); t = float(d["time"][0])
    w = np.asarray(d["vel1"][0]); x1 = np.asarray(d["x1"][:]); x1f = np.asarray(d["x1f"][:]); p = np.asarray(d["press"][0])
    lat = np.degrees(np.asarray(d["lat"][0])); lon = np.degrees(np.asarray(d["lon"][0]))
    qp = sum(np.asarray(d[v][0]) for v in PRECIP); qc = sum(np.asarray(d[v][0]) for v in CLOUD)
    dz = np.diff(x1f)[:, None, None]; rate = np.abs(w) / dz
    out = {"time": t}
    for name, idx in (("max_up", int(np.argmax(w))), ("max_down", int(np.argmin(w)))):
        k, j, i = np.unravel_index(idx, w.shape)
        out[name] = {"w": float(w[k, j, i]), "k": int(k), "p_bar": float(p[k, j, i] / 1e5), "lat": float(lat[j, i]), "lon": float(lon[j, i]),
                     "q_precip": float(qp[k, j, i]), "q_cloud": float(qc[k, j, i]), "T_v_s": float(dz[k, 0, 0] / abs(w[k, j, i]))}
    flat = rate.reshape(-1); qpf = qp.reshape(-1); wf = w.reshape(-1)
    for pc in (0.1, 1.0):
        thr = np.percentile(flat, 100 - pc); sel = flat > thr
        out[f"fastest_{pc}pct"] = {"cells": int(sel.sum()), "share_up": float((wf[sel] > 0).mean()),
                                   **{f"share_precip_gt_{th:g}": float((qpf[sel] > th).mean()) for th in THR},
                                   "share_precip_gt_1e-12_up": float((qpf[sel & (wf > 0)] > 1e-12).mean()), "share_precip_gt_1e-12_down": float((qpf[sel & (wf < 0)] > 1e-12).mean()),
                                   "median_q_precip": float(np.median(qpf[sel]))}
    out["domain_share_precip_gt_1e-12"] = float((qpf > 1e-12).mean())
    d.close(); return out
if __name__ == "__main__":
    res = [one(f) for f in sorted(glob.glob(os.path.join(sys.argv[1], "deck.out0.*.nc")))]
    json.dump(res, open(os.path.join(sys.argv[2], "wsign_condensate.json"), "w"), indent=1)
    for r in res:
        u, dn = r["max_up"], r["max_down"]; f1, f2 = r["fastest_0.1pct"], r["fastest_1.0pct"]
        print(f"t={r['time']/3600:5.1f}h up {u['w']:+.2f} ({u['p_bar']:.2f}bar lat {u['lat']:.0f} qp {u['q_precip']:.1e}) down {dn['w']:+.2f} ({dn['p_bar']:.2f}bar lat {dn['lat']:.0f} qp {dn['q_precip']:.1e}) | 0.1%: up {f1['share_up']:.2f} precip {f1['share_precip_gt_1e-12']:.2f}/{f1['share_precip_gt_1e-08']:.2f} | 1%: up {f2['share_up']:.2f} precip {f2['share_precip_gt_1e-12']:.2f}/{f2['share_precip_gt_1e-08']:.2f} | domain precip {r['domain_share_precip_gt_1e-12']:.2f}", flush=True)
