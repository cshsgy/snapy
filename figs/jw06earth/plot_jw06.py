"""Figures: (1) surface-pressure minimum curves over the run; (2) the three limits over the measured day.
Usage: python plot_jw06.py <run_dir> <limits_json> <out_png> <title>"""
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run_dir, lim_json, out_png, title = sys.argv[1:5]
rows = list(csv.DictReader(open(f"{run_dir}/steps.csv")))
t = np.array([float(r["t"]) for r in rows]) / 86400.0
ps = np.array([float(r["ps_min"]) for r in rows]) / 100.0
psl = np.array([float(r["psl_min"]) for r in rows]) / 100.0
dt = np.array([float(r["dt"]) for r in rows]); bound = np.array([float(r["dt_bound"]) for r in rows])
res = json.load(open(lim_json))["hours"]
hrs = np.array([r["hour"] for r in res]); h0 = hrs[0]
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
ax = axs[0]
import os
if os.path.exists(f"{run_dir}/psurf.json"):
    pr = json.load(open(f"{run_dir}/psurf.json"))
    ax.plot([r["hour"] / 24 for r in pr], [r["ps_min_hPa"] for r in pr], color="k", lw=1.8, label="reduced to the analytic JW06 surface z_s(lat)  (marker; hourly)")
ax.plot(t, psl, color="C3", lw=0.8, label="reduced to z = 0  (per step)")
ax.plot(t, ps, color="C0", lw=0.8, label="raw lowest-level (688 m) minimum  (per step)")
ax.axvspan(h0 / 24, (hrs[-1]) / 24, color="gold", alpha=0.3, label="measured day")
ax.set_xlabel("model day"); ax.set_ylabel("global minimum (hPa)"); ax.set_title("surface-pressure minimum"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
ax2 = ax.twinx(); ax2.plot(t, dt, color="gray", lw=0.6, alpha=0.6); ax2.set_ylabel("solver dt (s)", color="gray")
ax = axs[1]
for name, col, lab in [("T_h", "C0", "horizontal adv. min(w2,w3)/|u_h|"), ("T_v", "C3", "vertical adv. dz/|w|"), ("T_a2", "C2", "acoustic x2 w2/(|u2|+c)"), ("T_a3", "C8", "acoustic x3 w3/(|u3|+c)")]:
    ax.plot(hrs - h0, [r[name]["min"] for r in res], "-o", color=col, ms=3, label=f"{lab} min")
    ax.plot(hrs - h0, [r[name]["p1"] for r in res], "--", color=col, lw=0.8, label=f"{name} 1st pct")
sel = (t * 24 >= h0) & (t * 24 <= hrs[-1])
ax.plot(t[sel] * 24 - h0, bound[sel] / 0.5, ":", color="k", lw=1, label="solver bound / 0.5")
ax.set_yscale("log"); ax.set_xlabel(f"hour from day {h0/24:.0f}"); ax.set_ylabel("limit (s)"); ax.set_title("limits over the measured day"); ax.legend(fontsize=6.5); ax.grid(alpha=0.3, which="both")
ax = axs[2]
sty = {"T_h": ("o", "C0"), "T_v": ("s", "C3"), "T_a2": ("^", "C2"), "T_a3": ("v", "C8")}
for name, (m, col) in sty.items():
    ax.scatter([r[name]["argmin"]["lon_deg"] for r in res], [r[name]["argmin"]["lat_deg"] for r in res], marker=m, c=hrs - h0, cmap="viridis", s=50, edgecolor="k", linewidths=0.4, label=name, vmin=0, vmax=24)
ax.set_xlim(0, 360); ax.set_ylim(-90, 90); ax.set_xlabel("longitude (deg)"); ax.set_ylabel("latitude (deg)"); ax.set_title("argmin of each limit (colour = hour)"); ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)
fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(out_png, dpi=130); print("figure:", out_png)
