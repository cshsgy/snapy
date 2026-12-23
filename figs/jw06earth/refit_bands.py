"""Refit for Xi 1797984881 / Zoey 1797985303: band amplitudes of FILTER MINUS CONTROL
on the A13 JW06 arms, hour by hour, plus the difference of the per-run band RMS.
Pairing: the hourly dump h of each arm is the first state at or after t0 + h*3600,
so the two arms' dumps differ in time by up to one step of the slower arm (<= 624 s);
both pairings are reported: (a) field difference at matched hour index, (b) RMS
difference. Fits: log-linear in the filter arm's cycle count over hours 6-42 and
the four 12-h segments, for two level sets (z >= 20 km; top five levels, 24.7-29.3 km).
Usage: python refit_bands.py <out_json> <ctl_dir> <filt_dir>"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_bands as nb

def fields(path):
    d = np.load(path); out = {}
    for b in range(6):
        rho = d[f"b{b}_rho"]; p = d[f"b{b}_press"]
        out[b] = {"T": p / (rho * nb.RD), "w": d[f"b{b}_vel1"], "p": p}
    return float(d["t"]), int(d["cycle"]), out

def band_levels(fld):
    nk = fld[0]["T"].shape[2]; res = {}
    for name in ("T", "w", "p"):
        per = {b: [] for b in nb.BANDS}
        for k in range(nk):
            acc = {b: 0.0 for b in nb.BANDS}
            for bk in range(6):
                r = nb.band_rms(fld[bk][name][:, :, k])
                for b in nb.BANDS: acc[b] += r[b] ** 2
            for b in nb.BANDS: per[b].append(float(np.sqrt(acc[b] / 6)))
        res[name] = per
    return res

def main(out_json, ctl, filt):
    fc = sorted(glob.glob(os.path.join(ctl, "prim_h*.npz"))); ff = sorted(glob.glob(os.path.join(filt, "prim_h*.npz")))
    n = min(len(fc), len(ff)); rows = []
    for h in range(n):
        tc, cc, Fc = fields(fc[h]); tf, cf, Ff = fields(ff[h])
        diff = {b: {nm: Ff[b][nm] - Fc[b][nm] for nm in ("T", "w", "p")} for b in range(6)}
        rows.append({"hour": h, "t_ctl": tc, "t_filt": tf, "dt_pair_s": tf - tc, "cycle_filt": cf, "cycle_ctl": cc,
                     "diff": band_levels(diff), "ctl": band_levels(Fc), "filt": band_levels(Ff)})
        print(f"h{h:02d} pair offset {tf-tc:+.0f} s", flush=True)
    z = (np.load(os.path.join(ctl, "coords.npz"))["b0_x1v"][3:-3] - np.load(os.path.join(ctl, "coords.npz"))["b0_x1f"][3]) / 1e3
    sets = {"z_ge_20km": [k for k in range(len(z)) if z[k] >= 20.0], "top5": list(range(len(z) - 5, len(z)))}
    fits = {}
    cyc = np.array([r["cycle_filt"] for r in rows]); hrs = np.arange(n)
    for kind in ("diff", "rmsdiff"):
        for name in ("T", "w", "p"):
            for b in ("2cell", "5cell", "large"):
                for sname, ks in sets.items():
                    if kind == "diff":
                        a = np.array([np.sqrt(np.mean(np.square([r["diff"][name][b][k] for k in ks]))) for r in rows])
                    else:
                        a = np.array([np.sqrt(np.mean(np.square([r["filt"][name][b][k] for k in ks]))) - np.sqrt(np.mean(np.square([r["ctl"][name][b][k] for k in ks]))) for r in rows])
                    key = f"{kind}/{name}/{b}/{sname}"; ent = {"series": a.tolist()}
                    pos = a > 0
                    sel = (hrs >= 6) & (hrs <= 42) & pos
                    ent["fit_h6_42_pct_per_step"] = float(100 * (np.exp(np.polyfit(cyc[sel], np.log(a[sel]), 1)[0]) - 1)) if sel.sum() > 3 else None
                    seg = {}
                    for h0, h1 in ((0, 12), (12, 24), (24, 36), (36, 48)):
                        if h1 < n and a[h0] > 0 and a[h1] > 0: seg[f"h{h0}-{h1}"] = float(100 * ((a[h1] / a[h0]) ** (1.0 / (cyc[h1] - cyc[h0])) - 1))
                    ent["segments_pct_per_step"] = seg; fits[key] = ent
    json.dump({"z_km": z.tolist(), "level_sets": sets, "rows": rows, "fits": fits}, open(out_json, "w"), indent=1)
    for key, ent in fits.items():
        if key.startswith("diff/") and "large" not in key:
            print(f"{key:28s} fit h6-42 {ent['fit_h6_42_pct_per_step']:+.2f}%/step  " + "  ".join(f"{k}:{v:+.2f}" for k, v in ent["segments_pct_per_step"].items()), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
