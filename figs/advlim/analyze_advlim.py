"""Advective and acoustic step limits on the moist Jupiter C48 developed flow.

Reads the hourly netcdf outputs of the Stage-1 driver (prim variables on the six
gnomonic-equiangle panels, lon/lat per cell) and computes, per cell,
  T_h  = min(w2, w3) / |u_h|          horizontal advective limit
  T_2  = w2 / |u2|,  T_3 = w3 / |u3|   per-direction form
  T_v  = dz / |u1|                     vertical advective limit
  T_a1 = dz/(|u1|+c), T_a2 = w2/(|u2|+c), T_a3 = w3/(|u3|+c)   acoustic, per direction
with w2, w3 the perpendicular distances between the x2 (resp. x3) faces of the
cell on the sphere at radius r = x1 (true face widths of the gnomonic-equiangle
cubed sphere, see widths()), dz = x1f[k+1]-x1f[k], c = sqrt(gamma p / rho) of
the local gas-plus-condensate mixture, and |u_h|^2 = u2^2 + u3^2 + 2 u2 u3 cos(theta)
(the panel axes are not orthogonal away from the panel centre; vel2/vel3 are
taken as the physical components along the two edge directions).
Usage: python analyze_advlim.py <run_dir> <out_dir>
"""
import glob, json, os, sys
import numpy as np
import netCDF4 as nc

RU = 8.314462618
MOLAR = {"dry": 1.5 * 1.008 + 0.15 * 4.0026, "H2O": 18.015, "NH3": 17.031, "H2S": 34.08}
GASES = ["H2O", "NH3", "H2S"]
CONDENSATES = {"H2O_l_": 18.015, "H2O_l_p_": 18.015, "NH3_s_": 17.031, "NH3_s_p_": 17.031,
               "NH4SH_s_": 51.11, "NH4SH_s_p_": 51.11}
CV_R_GAS, CV_R_COND = 2.5, 9.0
NPANEL = 48


def widths(r, alpha, beta, dalpha):
    """Perpendicular face widths (m) and axis angle for gnomonic-equiangle cells.

    P(alpha,beta) = r (1, X, Y)/delta with X=tan(alpha), Y=tan(beta),
    delta^2 = 1+X^2+Y^2. |dP/dalpha| = r(1+X^2)sqrt(1+Y^2)/delta^2,
    |dP/dbeta| = r(1+Y^2)sqrt(1+X^2)/delta^2, cos(theta) = -XY/sqrt((1+X^2)(1+Y^2)).
    The distance between the two x2 faces is the alpha edge length times sin(theta)."""
    X, Y = np.tan(alpha), np.tan(beta)
    d2 = 1.0 + X * X + Y * Y
    ha = r * (1.0 + X * X) * np.sqrt(1.0 + Y * Y) / d2 * dalpha
    hb = r * (1.0 + Y * Y) * np.sqrt(1.0 + X * X) / d2 * dalpha
    cth = -X * Y / np.sqrt((1.0 + X * X) * (1.0 + Y * Y))
    sth = np.sqrt(np.clip(1.0 - cth * cth, 0.0, 1.0))
    return ha * sth, hb * sth, cth


def sound_speed(d, k):
    rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0])
    ysum = np.zeros_like(rho); rmix = np.zeros_like(rho); cv = np.zeros_like(rho)
    for g in GASES:
        y = np.asarray(d[g][0]); ysum += y; rmix += y / MOLAR[g]; cv += y * CV_R_GAS / MOLAR[g]
    for cname, m in CONDENSATES.items():
        if cname in d.variables:
            y = np.asarray(d[cname][0]); ysum += y; cv += y * CV_R_COND / m
    ydry = 1.0 - ysum
    rmix += ydry / MOLAR["dry"]; cv += ydry * CV_R_GAS / MOLAR["dry"]
    rmix *= RU * 1e3; cv *= RU * 1e3          # J/(kg K): molar masses are g/mol
    gamma = (cv + rmix) / cv
    return np.sqrt(gamma * p / rho), p


def analyze_file(path):
    d = nc.Dataset(path)
    t = float(d["time"][0])
    x1 = d["x1"][:]; x1f = d["x1f"][:]; x2 = d["x2"][:]; x3 = d["x3"][:]
    lon = np.degrees(d["lon"][0]); lat = np.degrees(d["lat"][0])
    u1 = np.asarray(d["vel1"][0]); u2 = np.asarray(d["vel2"][0]); u3 = np.asarray(d["vel3"][0])
    dalpha = (np.pi / 2) / NPANEL
    # the file concatenates panels along x2 (3 of 48 cells) and x3 (2 of 48) with the
    # angle continuing across seams (x2 from -pi/4 to 5pi/4); fold back to panel-local
    def local(a):
        return (np.asarray(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    alpha = local(x2)[None, :] * np.ones((len(x3), 1))
    beta = local(x3)[:, None] * np.ones((1, len(x2)))
    A3 = np.broadcast_to(alpha[None], u1.shape); B3 = np.broadcast_to(beta[None], u1.shape)
    R3 = np.broadcast_to(np.asarray(x1)[:, None, None], u1.shape)
    w2, w3, cth = widths(R3, A3, B3, dalpha)
    dz = np.broadcast_to(np.diff(x1f)[:, None, None], u1.shape)
    c, p = sound_speed(d, None)
    eps = 1e-30
    uh = np.sqrt(np.clip(u2 * u2 + u3 * u3 + 2.0 * u2 * u3 * cth, 0.0, None))
    lim = {
        "T_h": np.minimum(w2, w3) / (uh + eps),
        "T_2": w2 / (np.abs(u2) + eps), "T_3": w3 / (np.abs(u3) + eps),
        "T_v": dz / (np.abs(u1) + eps),
        "T_a1": dz / (np.abs(u1) + c), "T_a2": w2 / (np.abs(u2) + c), "T_a3": w3 / (np.abs(u3) + c),
    }
    # corner distance in cells: distance of (alpha,beta) from the nearest panel corner
    il = (np.arange(len(x2)) % NPANEL)[None, :]; jl = (np.arange(len(x3)) % NPANEL)[:, None]
    dcorner2 = np.minimum(il + 0.5, NPANEL - il - 0.5); dcorner3 = np.minimum(jl + 0.5, NPANEL - jl - 0.5)
    dcorner = np.maximum(dcorner2, dcorner3)      # Chebyshev distance to the nearest corner, in cells
    out = {"time": t, "max_abs_u1": float(np.abs(u1).max()), "max_uh": float(uh.max()), "min_c": float(c.min()), "max_c": float(c.max())}
    for name, T in lim.items():
        flat = T.reshape(-1); idx = int(np.argmin(flat))
        k, j, i = np.unravel_index(idx, T.shape)
        out[name] = {
            "min": float(flat[idx]), "p1": float(np.percentile(flat, 1.0)), "median": float(np.median(flat)),
            "argmin": {"k": int(k), "j": int(j), "i": int(i), "panel_tile": int(j // NPANEL) * 3 + int(i // NPANEL),
                        "lat_deg": float(lat[j, i]), "lon_deg": float(lon[j, i]), "p_bar": float(p[k, j, i] / 1e5),
                        "z_km_above_bottom": float((x1[k] - x1f[0]) / 1e3), "corner_cells": float(dcorner[j, i]),
                        "u1": float(u1[k, j, i]), "u2": float(u2[k, j, i]), "u3": float(u3[k, j, i]), "c": float(c[k, j, i]),
                        "w2_m": float(w2[k, j, i]), "w3_m": float(w3[k, j, i]), "dz_m": float(dz[k, j, i])},
        }
    d.close()
    return out


def parse_diag(run_log):
    rows = []
    for line in open(run_log):
        if not line.startswith("DIAG"):
            continue
        kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
        rows.append({"t": float(kv["t"]), "dt": float(kv["dt"]), "bound": kv["bound"],
                     "dt_x1": float(kv["dt_x1"]), "dt_x2": float(kv["dt_x2"]), "dt_x3": float(kv["dt_x3"])})
    return rows


def main(run_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(run_dir, "deck.out0.*.nc")))
    res = [analyze_file(f) for f in files]
    diag = parse_diag(os.path.join(run_dir, "run.log")) if os.path.exists(os.path.join(run_dir, "run.log")) else []
    json.dump({"files": files, "hours": res, "diag": diag}, open(os.path.join(out_dir, "advlim.json"), "w"), indent=1)
    for r in res:
        print(f"t={r['time']/3600:6.2f} h  max|u1|={r['max_abs_u1']:.2f}  max|u_h|={r['max_uh']:.1f}  "
              + "  ".join(f"{n}: min {r[n]['min']:.0f} p1 {r[n]['p1']:.0f}" for n in ["T_h", "T_v", "T_a2", "T_a1"]))
    return res




def plot(out_dir, res, diag, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hrs = np.array([r["time"] / 3600.0 for r in res])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    # (a) where each minimum sits, coloured by hour
    ax = axs[0]
    sty = {"T_h": ("o", "horizontal  min(w2,w3)/|u_h|"), "T_v": ("s", "vertical  dz/|w|"), "T_a2": ("^", "acoustic x2  w2/(|u2|+c)"), "T_a3": ("v", "acoustic x3  w3/(|u3|+c)")}
    for name, (m, lab) in sty.items():
        lons = [r[name]["argmin"]["lon_deg"] for r in res]; lats = [r[name]["argmin"]["lat_deg"] for r in res]
        sc = ax.scatter(lons, lats, c=hrs, cmap="viridis", marker=m, s=55, edgecolor="k", linewidths=0.4, label=lab, vmin=0, vmax=24)
    ax.set_xlim(0, 360); ax.set_ylim(-90, 90); ax.set_xlabel("longitude (deg)"); ax.set_ylabel("latitude (deg)")
    ax.set_title("argmin of each limit, hour 0-24 (colour)"); ax.legend(fontsize=7, loc="lower left"); fig.colorbar(sc, ax=ax, label="hour")
    # (b) time series of min and 1st percentile
    ax = axs[1]
    for name, col in [("T_h", "C0"), ("T_v", "C3"), ("T_a2", "C2")]:
        ax.plot(hrs, [r[name]["min"] for r in res], "-o", color=col, ms=3, label=f"{name} min")
        ax.plot(hrs, [r[name]["p1"] for r in res], "--", color=col, label=f"{name} 1st pct")
    if diag:
        td = np.array([d["t"] for d in diag]) / 3600.0
        ax.plot(td, [d["dt_x1"] for d in diag], ":", color="k", lw=1, label="solver dt_x1 (vertical bound, cfl-free)")
        ax.plot(td, [d["dt_x2"] / 0.45 for d in diag], ":", color="gray", lw=1, label="solver dt_x2 / 0.45 (acoustic x2)")
    ax.set_yscale("log"); ax.set_xlabel("hour of developed flow (from the day-6 control state)"); ax.set_ylabel("limit (s)")
    ax.set_title("limits over one model day"); ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
    # (c) pressure level of each argmin
    ax = axs[2]
    for name, col in [("T_h", "C0"), ("T_v", "C3"), ("T_a2", "C2")]:
        ax.plot(hrs, [r[name]["argmin"]["p_bar"] for r in res], "-o", color=col, ms=3, label=name)
    ax.set_yscale("log"); ax.invert_yaxis(); ax.set_xlabel("hour"); ax.set_ylabel("pressure of the argmin (bar)")
    ax.set_title("where in the column the minimum sits"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    path = os.path.join(out_dir, "advlim.png"); fig.savefig(path, dpi=130); print("figure:", path)
    return path


if __name__ == "__main__":
    _res = main(sys.argv[1], sys.argv[2])
    _diag = json.load(open(os.path.join(sys.argv[2], "advlim.json")))["diag"]
    plot(sys.argv[2], _res, _diag, sys.argv[3] if len(sys.argv) > 3 else "moist Jupiter C48, FP64 cfl 0.45, one day from the day-6 control state")
