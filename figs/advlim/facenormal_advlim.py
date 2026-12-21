"""Face-normal variant of the per-direction limits (Xi 1797891931): the velocity
normal to each x2 (x3, x1) face is the average of the two adjacent cell-centred
components inside a panel (faces on panel seams are skipped, the seam-crossing
average is not defined in one panel's basis); the width at a face is the mean
of the two adjacent cells' perpendicular widths. Reports min / 1st pct / argmin
per hour next to the cell-centred values of analyze_advlim.py."""
import glob, json, os, sys
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_advlim as al

def face_limits(path):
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
    c, p = al.sound_speed(d, None)
    N = al.NPANEL; eps = 1e-30
    # interior x2 faces: between cell i and i+1 with (i+1) % N != 0
    i_ok = np.array([(i + 1) % N != 0 for i in range(shp[2] - 1)])
    u2f = 0.5 * (u2[:, :, :-1] + u2[:, :, 1:])[:, :, i_ok]; w2f = 0.5 * (w2[:, :, :-1] + w2[:, :, 1:])[:, :, i_ok]; c2f = 0.5 * (c[:, :, :-1] + c[:, :, 1:])[:, :, i_ok]
    j_ok = np.array([(j + 1) % N != 0 for j in range(shp[1] - 1)])
    u3f = 0.5 * (u3[:, :-1, :] + u3[:, 1:, :])[:, j_ok, :]; w3f = 0.5 * (w3[:, :-1, :] + w3[:, 1:, :])[:, j_ok, :]; c3f = 0.5 * (c[:, :-1, :] + c[:, 1:, :])[:, j_ok, :]
    u1f = 0.5 * (u1[:-1] + u1[1:]); dzf = 0.5 * (np.diff(x1f)[:-1] + np.diff(x1f)[1:])[:, None, None]; c1f = 0.5 * (c[:-1] + c[1:])
    lim = {"T_2f": w2f / (np.abs(u2f) + eps), "T_3f": w3f / (np.abs(u3f) + eps), "T_vf": dzf / (np.abs(u1f) + eps),
           "T_a2f": w2f / (np.abs(u2f) + c2f), "T_a3f": w3f / (np.abs(u3f) + c3f), "T_a1f": dzf / (np.abs(u1f) + c1f)}
    imap2 = np.arange(shp[2] - 1)[i_ok]; jmap3 = np.arange(shp[1] - 1)[j_ok]
    out = {"time": t}
    for name, T in lim.items():
        flat = T.reshape(-1); idx = int(np.argmin(flat)); k, j, i = np.unravel_index(idx, T.shape)
        if name in ("T_2f", "T_a2f"): i = int(imap2[i])
        if name in ("T_3f", "T_a3f"): j = int(jmap3[j])
        out[name] = {"min": float(flat[idx]), "p1": float(np.percentile(flat, 1.0)),
                     "argmin": {"k": int(k), "j": int(j), "i": int(i), "lat_deg": float(lat[j, i]), "lon_deg": float(lon[j, i]), "p_bar": float(p[min(k, shp[0]-1), j, i] / 1e5)}}
    d.close(); return out

if __name__ == "__main__":
    run_dir, out_dir = sys.argv[1], sys.argv[2]
    res = [face_limits(f) for f in sorted(glob.glob(os.path.join(run_dir, "deck.out0.*.nc")))]
    json.dump(res, open(os.path.join(out_dir, "advlim_facenormal.json"), "w"), indent=1)
    for n in ["T_2f", "T_3f", "T_vf", "T_a2f", "T_a3f", "T_a1f"]:
        mins = [r[n]["min"] for r in res]; p1 = [r[n]["p1"] for r in res]
        a0, a1 = res[0][n]["argmin"], res[-1][n]["argmin"]
        print(f"{n}: min h0 {mins[0]:.0f} h24 {mins[-1]:.0f} range {min(mins):.0f}-{max(mins):.0f}; p1 {min(p1):.0f}-{max(p1):.0f}; argmin h0 lat {a0['lat_deg']:.1f} lon {a0['lon_deg']:.1f} p {a0['p_bar']:.2f}; h24 lat {a1['lat_deg']:.1f} lon {a1['lon_deg']:.1f} p {a1['p_bar']:.2f}")
