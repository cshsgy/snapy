"""Jupiter pair (Xi 1797985261 / 1797986003): band-power excess of the #446 filter run dev6g32
(FP32 perturbation form, cfl 1.35, 73 steps, sedimentation off, kinetics off) against the FP32
control dev6b (cfl 0.45, 210 steps) from the same day-6 dump, at t=0 and the end of the day;
same band definition as figs/jw06earth/noise_bands.py (2-D FFT per 48x48 face per level, Hann
window, bands 2-2.5 / 4-6 / >12 cells, RMS over the six faces); fields w, T, p, u_h.
Detection floor from the A12 FP64 control's 25 hourly snapshots: hour-to-hour scatter of the
same band RMS.  Usage: python jupiter_pair_bands.py <out_json> <ctl_dir> <filt_dir> <a12_dir>"""
import glob, json, os, sys
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_advlim as al
N = 48; RU = 8.314462618
BANDS = {"2cell": (2.0, 2.5), "5cell": (4.0, 6.0), "large": (12.0, 1e9)}
ky = np.fft.fftfreq(N)[:, None]; kx = np.fft.fftfreq(N)[None, :]
kmag = np.sqrt(kx * kx + ky * ky); wl = np.where(kmag > 0, 1.0 / np.maximum(kmag, 1e-12), 1e9)
MASKS = {b: (wl >= lo) & (wl < hi) for b, (lo, hi) in BANDS.items()}
hann = np.hanning(N)[:, None] * np.hanning(N)[None, :]; wpow = (hann ** 2).mean()
def band_rms(face):
    f = face - face.mean(); F = np.fft.fft2(f * hann) / N; P = (np.abs(F) ** 2) / (N * N) / wpow
    return {b: float(np.sqrt(P[m].sum())) for b, m in MASKS.items()}
def gas_R(d):
    ysum = 0; rmix = 0
    for g in al.GASES: y = np.asarray(d[g][0]); ysum = ysum + y; rmix = rmix + y / al.MOLAR[g]
    for c, m in al.CONDENSATES.items():
        if c in d.variables: ysum = ysum + np.asarray(d[c][0])
    rmix = rmix + (1.0 - ysum) / al.MOLAR["dry"]
    return rmix * RU * 1e3
def fields(path):
    d = nc.Dataset(path); t = float(d["time"][0])
    rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0]); R = gas_R(d)
    out = {"w": np.asarray(d["vel1"][0]), "p": p, "T": p / (rho * R), "u2": np.asarray(d["vel2"][0]), "u3": np.asarray(d["vel3"][0])}
    x1 = np.asarray(d["x1"][:]); d.close(); return t, out, x1
def band_levels(F):
    nk = F["w"].shape[0]; res = {}
    for name in ("w", "T", "p", "u2", "u3"):
        per = {b: [] for b in BANDS}
        for k in range(nk):
            acc = {b: 0.0 for b in BANDS}
            for tj in range(2):
                for ti in range(3):
                    r = band_rms(F[name][k, tj * N:(tj + 1) * N, ti * N:(ti + 1) * N])
                    for b in BANDS: acc[b] += r[b] ** 2
            for b in BANDS: per[b].append(float(np.sqrt(acc[b] / 6)))
        res[name] = per
    res["uh"] = {b: list(np.sqrt(np.array(res["u2"][b]) ** 2 + np.array(res["u3"][b]) ** 2)) for b in BANDS}
    return res
def main(out_json, ctl, filt, a12):
    res = {"ctl": [], "filt": [], "a12": []}
    for tag, run in (("ctl", ctl), ("filt", filt)):
        for f in sorted(glob.glob(os.path.join(run, "deck.out0.*.nc"))):
            t, F, x1 = fields(f); res[tag].append({"t": t, "bands": band_levels(F)}); print(tag, f.split("/")[-1], "t=%.0f" % t, flush=True)
    res["z_km"] = ((x1 - x1[0]) / 1e3).tolist()
    for f in sorted(glob.glob(os.path.join(a12, "deck.out0.*.nc"))):
        t, F, _ = fields(f); res["a12"].append({"t": t, "bands": band_levels(F)}); print("a12 t=%.0f" % t, flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
if __name__ == "__main__":
    main(*sys.argv[1:5])
