"""Horizontal band amplitudes of the A13 JW06 arms (Xi 1797984137): per level,
the RMS of the 2-cell band (wavelength 2-2.5 cells) and the ~5-cell band
(wavelength 4-6 cells) and the large-scale band (> 12 cells) of T, w and p on
each 48x48 panel face, from the hourly primitive dumps of run_jw06_trial.py.
Spectral bands from a 2-D FFT of the level-mean-removed, Hann-windowed face
(window power corrected); RMS over the six faces.  Reports every saved time.
Usage: python noise_bands.py <out_json> <run_dir> [<run_dir> ...]"""
import glob, json, os, sys
import numpy as np
RD = 287.0; N = 48
BANDS = {"2cell": (2.0, 2.5), "5cell": (4.0, 6.0), "large": (12.0, 1e9)}
ky = np.fft.fftfreq(N)[:, None]; kx = np.fft.fftfreq(N)[None, :]
kmag = np.sqrt(kx * kx + ky * ky); wl = np.where(kmag > 0, 1.0 / np.maximum(kmag, 1e-12), 1e9)
MASKS = {b: (wl >= lo) & (wl < hi) for b, (lo, hi) in BANDS.items()}
hann = np.hanning(N)[:, None] * np.hanning(N)[None, :]; wpow = (hann ** 2).mean()

def band_rms(face2d):
    f = face2d - face2d.mean()
    F = np.fft.fft2(f * hann) / N; P = (np.abs(F) ** 2) / (N * N) / wpow  # Parseval: sum P = mean(f^2) (window-corrected); the N**3 of the first version was 6.93x too large in amplitude
    return {b: float(np.sqrt(P[m].sum())) for b, m in MASKS.items()}

def analyze_dump(path, coords):
    d = np.load(path); t = float(d["t"]); out = {"t": t, "day": t / 86400.0, "cycle": int(d["cycle"]), "retries": int(d["retries"]), "levels": {}}
    z = coords["b0_x1v"][3:-3] - float(coords["bottom"])
    out["z_km"] = (z / 1e3).tolist()
    fields = {}
    for b in range(6):
        rho = d[f"b{b}_rho"]; p = d[f"b{b}_press"]; w = d[f"b{b}_vel1"]
        fields[b] = {"T": p / (rho * RD), "w": w, "p": p, "u2": d[f"b{b}_vel2"], "u3": d[f"b{b}_vel3"]}
    nk = rho.shape[2]
    for name in ("T", "w", "p", "u2", "u3"):
        per_level = {b: [] for b in BANDS}; loc = {b: (0.0, None) for b in BANDS}
        for k in range(nk):
            acc = {b: 0.0 for b in BANDS}
            for bk in range(6):
                r = band_rms(fields[bk][name][:, :, k])
                for b in BANDS:
                    acc[b] += r[b] ** 2
                    if r[b] > loc[b][0]:
                        lat = coords[f"b{bk}_lat"][3:-3, 3:-3]
                        loc[b] = (r[b], {"level": k, "z_km": float(z[k] / 1e3), "panel": bk, "lat_mean_deg": float(np.degrees(lat).mean()), "lat_range_deg": [float(np.degrees(lat).min()), float(np.degrees(lat).max())]})
            for b in BANDS: per_level[b].append(float(np.sqrt(acc[b] / 6)))
        out["levels"][name] = per_level
        out["max_face"] = out.get("max_face", {}); out["max_face"][name] = {b: {"rms": loc[b][0], **(loc[b][1] or {})} for b in BANDS}
    return out

if __name__ == "__main__":
    out_json = sys.argv[1]; res = {}
    for run in sys.argv[2:]:
        coords = np.load(os.path.join(run, "coords.npz"))
        dumps = sorted(glob.glob(os.path.join(run, "prim_h*.npz")))
        res[os.path.basename(run)] = [analyze_dump(f, coords) for f in dumps]
        for r in res[os.path.basename(run)]:
            L = r["levels"]; nk = len(L["T"]["2cell"]); top = slice(nk - 5, nk)
            print(f"{os.path.basename(run)} day {r['day']:.2f} cyc {r['cycle']} retries {r['retries']}: "
                  + " ".join(f"{n}[{b}] all {np.sqrt(np.mean(np.square(L[n][b]))):.3e} top5 {np.sqrt(np.mean(np.square(L[n][b][top]))):.3e}" for n in ("T", "w", "p") for b in ("2cell", "5cell")), flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
