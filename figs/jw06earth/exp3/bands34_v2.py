"""Experiment 3 (v2: every band and direction half kept per panel) of Linfeng's revision 5: the 2.5-4 cell band and the 4-6 cell band split by
direction (|kx|>|ky| = waves along the panel x axis) and by panel, on the saved A13 dumps.
Same FFT, window and N^4 normalization as noise_bands.py.  Then band-power excess
sqrt(RMS_f^2 - RMS_c^2) with the control interpolated in time, levels >= 20 km, log-linear
fit in the filter arm's step count over hours 6-42 and 36-47 (hour 48 excluded).
Usage: python bands34.py <out_json> <ctl_dir> <filt_dir>"""
import glob, json, os, sys
import numpy as np
RD = 287.0; N = 48
BANDS = {"3cell": (2.5, 4.0), "5cell": (4.0, 6.0), "2cell": (2.0, 2.5)}
ky = np.fft.fftfreq(N)[:, None]; kx = np.fft.fftfreq(N)[None, :]
kmag = np.sqrt(kx * kx + ky * ky); wl = np.where(kmag > 0, 1.0 / np.maximum(kmag, 1e-12), 1e9)
along_x = np.abs(kx) > np.abs(ky)
MASKS = {}
for b, (lo, hi) in BANDS.items():
    m = (wl >= lo) & (wl < hi); MASKS[b] = m; MASKS[b + "_x"] = m & along_x; MASKS[b + "_y"] = m & ~along_x
hann = np.hanning(N)[:, None] * np.hanning(N)[None, :]; wpow = (hann ** 2).mean()

def band_pow(face2d):
    f = face2d - face2d.mean(); F = np.fft.fft2(f * hann) / N; P = (np.abs(F) ** 2) / (N * N) / wpow
    return {b: float(P[m].sum()) for b, m in MASKS.items()}

def analyze(path, coords):
    d = np.load(path); t = float(d["t"]); out = {"t": t, "cycle": int(d["cycle"]), "levels": {}, "panel": {}}
    z = coords["b0_x1v"][3:-3] - float(coords["bottom"]); out["z_km"] = (z / 1e3).tolist(); nk = len(z)
    for name in ("T", "w", "p", "u2", "u3"):
        per = {b: np.zeros(nk) for b in MASKS}; pp = {b: np.zeros((6, nk)) for b in MASKS}
        for bk in range(6):
            rho = d[f"b{bk}_rho"]; p = d[f"b{bk}_press"]
            fld = {"T": p / (rho * RD), "w": d[f"b{bk}_vel1"], "p": p, "u2": d[f"b{bk}_vel2"], "u3": d[f"b{bk}_vel3"]}[name]
            for k in range(nk):
                r = band_pow(fld[:, :, k])
                for b in MASKS: per[b][k] += r[b] / 6
                for b in pp: pp[b][bk, k] = r[b]
        out["levels"][name] = {b: np.sqrt(v).tolist() for b, v in per.items()}   # six-face RMS amplitude
        out["panel"][name] = {b: np.sqrt(v).tolist() for b, v in pp.items()}    # per-panel amplitude
    return out

def fit(cyc, a):
    sel = a > 0
    return float(100 * (np.exp(np.polyfit(cyc[sel], np.log(a[sel]), 1)[0]) - 1)) if sel.sum() > 3 else None

if __name__ == "__main__":
    out_json, cdir, fdir = sys.argv[1:4]
    res = {}
    for tag, run in (("ctl", cdir), ("filt", fdir)):
        coords = np.load(os.path.join(run, "coords.npz")); dumps = sorted(glob.glob(os.path.join(run, "prim_h*.npz")))
        res[tag] = [analyze(f, coords) for f in dumps]; print(tag, len(dumps), "dumps", flush=True)
    C, F = res["ctl"], res["filt"]; tc = np.array([r["t"] for r in C]); tf = np.array([r["t"] for r in F]); cyc = np.array([r["cycle"] for r in F])
    z = np.array(F[0]["z_km"]); hi = z >= 20.0; H = len(F); rates = {}
    def excess_series(get):
        pc = np.array([get(r) ** 2 for r in C]); pf = np.array([get(r) ** 2 for r in F])
        pc_at = np.array([[np.interp(tf[h], tc, pc[:, k]) for k in range(pc.shape[1])] for h in range(H)])
        ex2 = (pf - pc_at)[:, hi].mean(axis=1); return np.sqrt(np.maximum(ex2, 0))
    for name in ("w", "T", "p", "uh"):
        for b in MASKS:
            g = (lambda r: np.sqrt(np.array(r["levels"]["u2"][b]) ** 2 + np.array(r["levels"]["u3"][b]) ** 2)) if name == "uh" else (lambda r: np.array(r["levels"][name][b]))
            ex = excess_series(g); w1 = (np.arange(H) >= 6) & (np.arange(H) <= 42); w2 = (np.arange(H) >= 36) & (np.arange(H) <= 47)
            rates[f"{name}/{b}"] = {"h6-42": fit(cyc[w1], ex[w1]), "h36-47": fit(cyc[w2], ex[w2]), "excess_h36-47_mean": float(ex[36:48].mean()), "excess_h24": float(ex[24]), "excess_h36": float(ex[36])}
        for bk in range(6):
            for b in ("5cell", "3cell"):
                g = (lambda r, bk=bk, b=b: np.sqrt(np.array(r["panel"]["u2"][b][bk]) ** 2 + np.array(r["panel"]["u3"][b][bk]) ** 2)) if name == "uh" else (lambda r, bk=bk, b=b: np.array(r["panel"][name][b][bk]))
                ex = excess_series(g); w1 = (np.arange(H) >= 6) & (np.arange(H) <= 42)
                rates[f"{name}/{b}/panel{bk}"] = {"h6-42": fit(cyc[w1], ex[w1]), "excess_h36-47_mean": float(ex[36:48].mean())}
    res["rates"] = rates
    json.dump(res, open(out_json, "w"))
    for k, v in rates.items(): print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
