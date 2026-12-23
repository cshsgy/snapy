"""Band amplitudes and growth rates for the resting-column box runs (Xi 1797989766 fit rule).
Per dump: 2-D FFT per level of the periodic 48x48 field (no window), P = |F|^2/N^4 so sum P =
mean(f^2); bands at wavelengths 2-2.5, 2.5-4 and 4-6 cells; rms amplitude per band for the levels
at or above 20 km (top nine) and the whole column, for w, T, p and horizontal wind (u2 and u3
transformed separately, band powers added).
Fit per Xi: per band, from the dump where the w rms first reaches 10x its early minimum until it
first reaches 0.1 m/s; if a band never grows 10x, the second half of the run (flagged).
Rate = exp(slope of ln(rms) vs step) - 1, in % per step.  Where the rule's window runs past
step 300, the fit ending at step 300 is reported alongside (w_end300).
Usage: python box_bands.py <out_json> <run_dir> [<run_dir> ...]"""
import glob, json, os, sys
import numpy as np
N = 48; RD = 287.0
BANDS = {"2cell": (2.0, 2.5), "3cell": (2.5, 4.0), "5cell": (4.0, 6.0)}
ky = np.fft.fftfreq(N)[:, None]; kx = np.fft.fftfreq(N)[None, :]
kmag = np.sqrt(kx * kx + ky * ky); wl = np.where(kmag > 0, 1.0 / np.maximum(kmag, 1e-12), 1e9)
MASKS = {b: (wl >= lo) & (wl < hi) for b, (lo, hi) in BANDS.items()}

def band_rms(face):
    f = face - face.mean(); P = (np.abs(np.fft.fft2(f)) ** 2) / (N ** 4)
    return {b: float(np.sqrt(P[m].sum())) for b, m in MASKS.items()}

def analyze(path):
    d = np.load(path); rho = d["rho"]; p = d["press"]   # (nx3, nx2, nx1) interior
    fields = {"w": d["vel1"], "T": p / (rho * RD), "p": p, "u2": d["vel2"], "u3": d["vel3"]}
    nk = rho.shape[2]; out = {"t": float(d["t"]), "cycle": int(d["cycle"]), "levels": {}}
    for name, f in fields.items():
        per = {b: [] for b in BANDS}
        for k in range(nk):
            r = band_rms(f[:, :, k])
            for b in BANDS: per[b].append(r[b])
        out["levels"][name] = per
    # horizontal wind: u2 and u3 transformed separately, band powers added (not the FFT of the speed)
    out["levels"]["uh"] = {b: [float(np.sqrt(a * a + c * c)) for a, c in zip(out["levels"]["u2"][b], out["levels"]["u3"][b])] for b in BANDS}
    return out

def fit_fixed(cyc, a, start_step, end_step):
    """log-linear fit of the positive values between two step numbers (inclusive)"""
    a = np.asarray(a, float); cyc = np.asarray(cyc, float); m = (cyc >= start_step) & (cyc <= end_step) & (a > 0)
    if m.sum() < 4: return {"rate_pct": None, "points": int(m.sum()), "start_step": start_step, "end_step": end_step}
    slope = np.polyfit(cyc[m], np.log(a[m]), 1)[0]
    return {"rate_pct": float(100 * (np.exp(slope) - 1)), "points": int(m.sum()), "start_step": int(start_step), "end_step": int(end_step)}

def fit_xi(cyc, a, run_name, band):
    a = np.asarray(a, float); cyc = np.asarray(cyc, float); H = len(a); pos = a > 0
    if pos.sum() < 4: return {"rate_pct": None, "note": "fewer than four positive points", "start_step": None, "end_step": None, "points": int(pos.sum())}
    early_n = max(3, H // 10); early = a[:early_n][pos[:early_n]].min() if pos[:early_n].any() else a[pos].min()
    start = next((i for i in range(H) if pos[i] and a[i] >= 10 * early), None); note = ""
    if start is None or start >= H - 3:
        start = H // 2; note = "never 10x: second half"
    end = next((i for i in range(start, H) if a[i] >= 0.1), H - 1)
    idx = [i for i in range(start, end + 1) if pos[i]]
    if len(idx) < 4: return {"rate_pct": None, "note": note or "too few points", "start_step": int(cyc[start]), "end_step": int(cyc[end]), "points": len(idx)}
    slope = np.polyfit(cyc[idx], np.log(a[idx]), 1)[0]
    return {"rate_pct": float(100 * (np.exp(slope) - 1)), "start_step": int(cyc[start]), "end_step": int(cyc[end]), "points": len(idx), "note": note}

if __name__ == "__main__":
    out_json = sys.argv[1]; res = {}
    for run in sys.argv[2:]:
        name = os.path.basename(run.rstrip("/")); dumps = sorted(glob.glob(os.path.join(run, "prim_s*.npz")))
        dumps = [f for f in dumps if "_final" not in f] + [f for f in dumps if "_final" in f]
        if not dumps: print(f"== {name}: no prim_s*.npz dumps"); continue
        recs = [analyze(f) for f in dumps]; cyc = [r["cycle"] for r in recs]
        coords = np.load(os.path.join(run, "coords.npz")); z = coords["x1v"][3:-3]; hi = z >= 20000.0
        series = {}; rates = {}
        for fld in ("w", "T", "p", "uh"):
            for b in BANDS:
                for sname, sel in (("ge20km", hi), ("all", np.ones_like(hi))):
                    s = [float(np.sqrt(np.mean(np.array(r["levels"][fld][b])[sel] ** 2))) for r in recs]
                    series[f"{fld}/{b}/{sname}"] = s
        for b in BANDS:
            for sname in ("ge20km", "all"):
                wkey = f"w/{b}/{sname}"; fw = fit_xi(cyc, series[wkey], name, b)
                rates[f"{b}/{sname}"] = {"w": fw}
                if fw.get("rate_pct") is not None and fw.get("end_step", 0) > 300:   # Xi 1797993111: also the fit ending at step 300
                    rates[f"{b}/{sname}"]["w_end300"] = fit_fixed(cyc, series[wkey], fw["start_step"], 300)
                if fw.get("rate_pct") is not None:   # other fields over the same window
                    i0 = cyc.index(fw["start_step"]); i1 = cyc.index(fw["end_step"]) + 1
                    for fld in ("T", "p", "uh"):
                        a = np.array(series[f"{fld}/{b}/{sname}"][i0:i1]); c = np.array(cyc[i0:i1], float); m = a > 0
                        rates[f"{b}/{sname}"][fld] = float(100 * (np.exp(np.polyfit(c[m], np.log(a[m]), 1)[0]) - 1)) if m.sum() >= 4 else None
        res[name] = {"cycles": cyc, "t": [r["t"] for r in recs], "series": series, "rates": rates, "n_dumps": len(recs)}
        print(f"== {name}: {len(recs)} dumps, steps {cyc[0]}..{cyc[-1]}")
        for k, v in rates.items():
            w = v["w"]; print(f"  {k:14s} w {w.get('rate_pct') if w.get('rate_pct') is None else round(w['rate_pct'], 3)} %/step  window {w.get('start_step')}-{w.get('end_step')} ({w.get('points')} pts) {w.get('note', '')}  T {v.get('T') if v.get('T') is None else round(v['T'], 3)}  p {v.get('p') if v.get('p') is None else round(v['p'], 3)}  uh {v.get('uh') if v.get('uh') is None else round(v['uh'], 3)}")
        ws = series["w/5cell/ge20km"]; print(f"  w rms 4-6 cells >=20 km: first {ws[0]:.3e} min {min(ws):.3e} last {ws[-1]:.3e}")
    json.dump(res, open(out_json, "w"))
