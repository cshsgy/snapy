"""Band-power refit (Xi 1797985538, Zoey 1797985525): excess = sqrt(RMS_filter^2 - RMS_control^2)
with the control's band power interpolated in time to the filter arm's dump times; filter-only
fit beside it; dropped points; window sensitivity; offset error for the field-difference form;
hourly large-scale w ratio; excess w:T:p per 12-h segment and level by level at h24/h36;
horizontal wind (u2, u3 combined) in the same bands.  Reads out_noise_bands.json (noise_bands.py
with u2/u3) and out_refit_bands.json (field-difference form).  Usage: python refit_power.py <bands_json> <refit_json> <out_json>"""
import json, sys
import numpy as np
bands = json.load(open(sys.argv[1])); refit = json.load(open(sys.argv[2]))
C = bands["ctl"]; F = bands["filt_1.5"]; z = np.array(refit["z_km"]); nk = len(z)
SETS = {"z_ge_20km": [k for k in range(nk) if z[k] >= 20.0], "top5": list(range(nk - 5, nk))}
FIELDS = ("w", "T", "p", "uh"); BANDS = ("2cell", "5cell", "large")
tc = np.array([r["t"] for r in C]); tf = np.array([r["t"] for r in F]); cyc = np.array([r["cycle"] for r in F]); H = len(F)
def lvl(r, name, b):
    if name == "uh": return np.sqrt(np.array(r["levels"]["u2"][b]) ** 2 + np.array(r["levels"]["u3"][b]) ** 2)
    return np.array(r["levels"][name][b])
def agg(r, name, b, ks): return float(np.sqrt(np.mean(lvl(r, name, b)[ks] ** 2)))
def fit(a, hsel):
    sel = np.array([h in hsel and a[h] > 0 for h in range(H)])
    return (float(100 * (np.exp(np.polyfit(cyc[sel], np.log(a[sel]), 1)[0]) - 1)), int(sel.sum())) if sel.sum() > 3 else (None, int(sel.sum()))
out = {"windows": {}, "excess_series": {}, "filter_only_fit": {}, "dropped": {}, "segments": {}, "offset_error": {}, "large_w_ratio": {}, "ratios": {}, "profiles": {}}
WIN = {"h6-42": range(6, 43), "h6-36": range(6, 37), "h12-42": range(12, 43), "h12-36": range(12, 37)}
for sname, ks in SETS.items():
    for name in FIELDS:
        for b in BANDS:
            pc2 = np.array([agg(r, name, b, ks) ** 2 for r in C]); pf = np.array([agg(r, name, b, ks) for r in F])
            pc2_at_f = np.interp(tf, tc, pc2)
            ex2 = pf ** 2 - pc2_at_f; ex = np.where(ex2 > 0, np.sqrt(np.maximum(ex2, 0)), 0.0)
            key = f"{name}/{b}/{sname}"; out["excess_series"][key] = ex.tolist(); out["dropped"][key] = [int(h) for h in range(H) if ex2[h] <= 0]
            out["windows"][key] = {w: fit(ex, set(hs)) for w, hs in WIN.items()}
            out["filter_only_fit"][key] = fit(pf, set(range(6, 43)))
            out["segments"][key] = {f"h{h0}-{h1}": (float(100 * ((ex[h1] / ex[h0]) ** (1.0 / (cyc[h1] - cyc[h0])) - 1)) if ex[h0] > 0 and ex[h1] > 0 else None) for h0, h1 in ((0, 12), (12, 24), (24, 36), (36, 48))}
            if name == "w" and b == "large": out["large_w_ratio"][sname] = [float(pf[h] / np.sqrt(pc2_at_f[h])) for h in range(H)]
    for name in ("w", "T", "p"):
        for b in ("2cell", "5cell"):
            key = f"{name}/{b}/{sname}"; rc = np.array([agg(r, name, b, ks) for r in C])
            dd = np.array([abs(rc[min(h + 1, H - 1)] - rc[h]) for h in range(H)])
            offs = np.array([abs(r["dt_pair_s"]) for r in refit["rows"]]); err = dd * offs / 3600.0
            fd = np.array([np.sqrt(np.mean(np.array(r["diff"][name][b])[ks] ** 2)) for r in refit["rows"]])
            out["offset_error"][key] = {"max_err_over_fielddiff_h6_42": float(np.max(err[6:43] / np.maximum(fd[6:43], 1e-300))), "median": float(np.median(err[6:43] / np.maximum(fd[6:43], 1e-300)))}
    for seg, (h0, h1) in {"h0-12": (0, 12), "h12-24": (12, 24), "h24-36": (24, 36), "h36-48": (36, 48)}.items():
        out["ratios"][f"{sname}/{seg}"] = {name: float(np.mean(out["excess_series"][f"{name}/5cell/{sname}"][h0:h1 + 1])) for name in FIELDS}
for h in (24, 36):
    prof = {}
    for name in FIELDS:
        pc2 = np.array([lvl(r, name, "5cell") ** 2 for r in C]); pf2 = lvl(F[h], name, "5cell") ** 2
        pc2_at = np.array([np.interp(tf[h], tc, pc2[:, k]) for k in range(nk)]); ex2 = pf2 - pc2_at
        prof[name] = [float(np.sqrt(v)) if v > 0 else 0.0 for v in ex2]
    out["profiles"][f"h{h}"] = prof
out["z_km"] = z.tolist(); json.dump(out, open(sys.argv[3], "w"), indent=1)
for sname in SETS:
    for name in FIELDS:
        for b in ("2cell", "5cell"):
            key = f"{name}/{b}/{sname}"; w = out["windows"][key]
            print(f"{key:22s} power-excess fit " + " ".join(f"{k}:{v[0]:+.2f}%({v[1]})" if v[0] is not None else f"{k}:na" for k, v in w.items()) + f"  filter-only h6-42 {out['filter_only_fit'][key][0]:+.2f}%  dropped {out['dropped'][key]}  seg " + " ".join(f"{k}:{(('%+.2f' % v) if v is not None else 'na')}" for k, v in out["segments"][key].items()))
for key, v in out["offset_error"].items(): print("offset err", key, "max %.3f median %.3f" % (v["max_err_over_fielddiff_h6_42"], v["median"]))
for s in SETS: print("large-scale w ratio", s, ["%.2f" % v for v in out["large_w_ratio"][s][::6]])
for k, v in out["ratios"].items(): print("excess 5cell", k, {n: "%.2e" % x for n, x in v.items()})
