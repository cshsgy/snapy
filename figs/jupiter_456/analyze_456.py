"""Table + per-layer comparison + retry breakdown + clamp check for the split-settling arms (runs_b/)."""
import json, csv, math, os, re, sys
import torch
R = sys.argv[1] if len(sys.argv) > 1 else "runs_b"
arms = ["native_ctl045", "native_f15", "noop", "substep", "semilag"]
label = {"native_ctl045": "native, cfl 0.45, filter off (412 s control)", "native_f15": "native settling, filter cfl 1.5", "noop": "settling off, filter cfl 1.5, no operator (baseline)", "substep": "#456 substep (cfl_sub 0.9), filter cfl 1.5", "semilag": "#456 semi-lagrangian, filter cfl 1.5"}
sp = ["H2O(l,p)", "NH3(s,p)", "NH4SH(s,p)"]; cl = ["H2O(l)", "NH3(s)", "NH4SH(s)"]
out = []
def P(*a): out.append(" ".join(str(x) for x in a))
S = {}; T = {}; PR = {}; REDO = {}
for a in arms:
    S[a] = json.load(open(f"{R}/{a}/summary.json"))
    raw = [l.rstrip("\n").split(",") for l in open(f"{R}/{a}/steps.csv")]
    hdr = raw[0]; rows = raw[1:]
    # header has commas inside species names -> rebuild by position: first 9 fixed, then mass, energy, 3 col, 3 bot, 3 cloud, [3 min, 3 negmass, nsub]
    T[a] = rows
    PR[a] = json.load(open(f"{R}/{a}/profiles.json")) if os.path.exists(f"{R}/{a}/profiles.json") else None
    log = open(f"{R}/{a}/run.log").read()
    redos = re.findall(r"^REDO cycle=(\d+) t=([\d.]+) dt=([\d.]+) retries=(\d+)", log, re.M)
    causes = re.findall(r"causes:([a-z ]*)\)", log)
    REDO[a] = (redos, causes)
P("## Table (one simulated day each, CUDA FP64, reactions on, card empty before/after each run)\n")
P("| arm | steps | retries | dt median (min-max) s | binds x1 / other | wall s/simday | s/step (hydro+op) | op s/simday | op s/step | op share | nsub tot/max | dmass_rel | denergy_rel | clamped mass kg (H2O/NH3/NH4SH) |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for a in arms:
    s = S[a]; rows = T[a]
    dts = [float(r[2]) for r in rows]; med = sorted(dts)[len(dts)//2]
    x1 = sum(1 for r in rows if abs(float(r[3]) - float(r[4])) / float(r[3]) < 5e-3)
    nsub = (s.get("nsub_total", 0), s.get("nsub_max", 0))
    cm = s.get("clamped_mass", {})
    day = s["t_end"] / 86400
    P(f"| {a} | {s['steps']} | {s['retries']} | {med:.0f} ({min(dts):.0f}-{max(dts):.0f}) | {x1} / {len(rows)-x1} | {s['wall_per_simday']:.1f} ({day:.2f} day) | {s['wall_s']/s['steps']:.2f} | {s['op_wall_s']/max(day,1e-9):.1f} | {s['op_wall_s']/s['steps']:.3f} | {100*s['op_share']:.1f}% | {nsub[0]}/{nsub[1]} | {s['dmass_rel']:.1e} | {s['denergy_rel']:.1e} | " + "/".join(f"{cm.get(k,0):.1e}" for k in sp) + " |")
P("\n## Column totals at day end (kg; precipitate = net of production and evaporation; bottom = lowest active layer, closed bottom in all arms)\n")
P("| arm | t_end | " + " | ".join(f"col {k}" for k in sp) + " | " + " | ".join(f"bottom-layer {k}" for k in sp) + " | " + " | ".join(f"col {k}" for k in cl) + " | max|u1| end |")
P("|---|---|" + "---|" * 9 + "---|")
for a in arms:
    s = S[a]
    P(f"| {a} | {s['t_end']:.0f} | " + " | ".join(f"{s['col_end'][k]:.3e}" for k in sp) + " | " + " | ".join(f"{s['bot_end'][k]-s['bot0'][k]:.2e}" for k in sp) + " | " + " | ".join(f"{s['col_end'][k]:.3e}" for k in cl) + f" | {s['maxu1_end']:.2f} |")
P("\n## Per-layer precipitate mass at day end (profiles.json; level 0 = bottom, dz 3000 m)\n")
ref = PR["native_f15"]
for k in sp:
    P(f"\n### {k}")
    P("| arm | total kg | peak level (height above floor, km) | peak kg | levels holding 90% (lo-hi) | rel L1 vs native_f15 | same, profile shifted up one level | rel L1 vs native_ctl045 |")
    P("|---|---|---|---|---|---|---|---|")
    for a in arms:
        p = PR[a]["species"][k]; z = PR[a]["z"]; tot = sum(p); n = len(p)
        if tot <= 0: P(f"| {a} | 0 | - | - | - | - | - |"); continue
        pk = max(range(n), key=lambda i: p[i])
        # 90% mass band
        order = sorted(range(n), key=lambda i: -p[i]); acc = 0; band = []
        for i in order:
            band.append(i); acc += p[i]
            if acc >= 0.9 * tot: break
        l1f = sum(abs(x - y) for x, y in zip(p, PR["native_f15"]["species"][k])) / max(sum(PR["native_f15"]["species"][k]), 1e-300)
        l1c = sum(abs(x - y) for x, y in zip(p, PR["native_ctl045"]["species"][k])) / max(sum(PR["native_ctl045"]["species"][k]), 1e-300)
        ps1 = [0.0] + p[:-1]  # shifted up one level
        l1s = sum(abs(x - y) for x, y in zip(ps1, PR["native_f15"]["species"][k])) / max(sum(PR["native_f15"]["species"][k]), 1e-300)
        P(f"| {a} | {tot:.3e} | {pk} ({(z[pk]-z[0])/1e3+1.5:.0f}) | {p[pk]:.2e} | {min(band)}-{max(band)} | {l1f:.2f} | {l1s:.2f} | {l1c:.2f} |")
    # substep vs semilag direct
    ps = PR["substep"]["species"][k]; pl = PR["semilag"]["species"][k]
    P(f"substep vs semi-lagrangian rel L1 (semilag at its abort time, so not like-for-like): {sum(abs(x-y) for x,y in zip(ps,pl))/max(sum(ps),1e-300):.2f}")
rows = T["native_f15"]; w80 = float(rows[79][7]); w81 = float(rows[80][7]); w79 = float(rows[78][7])
P(f"\n## native_f15 cost without the rejected attempt: wall(cycle 81) - wall(cycle 80) = {w81-w80:.2f} s against {w80-w79:.2f} s for cycle 80 alone; rejected attempt ~ {w81-w80-(w80-w79):.2f} s; day cost {S['native_f15']['wall_per_simday']:.1f} s with it, {S['native_f15']['wall_per_simday']-(w81-w80-(w80-w79)):.1f} s without (chain-2 timing; chain-1 clean timing 222.6 s).")
P("\n## Retries (cycle, simulated time s, dt tried s) and causes latched (one warning line per block per rejection)\n")
for a in arms:
    redos, causes = REDO[a]
    from collections import Counter
    c = Counter(x.strip() for x in causes)
    P(f"- {a}: {len(redos)} retries" + (f"; first at cycle {redos[0][0]} t={float(redos[0][1]):.0f} dt={float(redos[0][2]):.0f}; last cycle {redos[-1][0]}" if redos else "") + (f"; causes {dict(c)}" if causes else ""))
    if redos and len(redos) <= 3:
        for r in redos: P(f"    cycle {r[0]} t={float(r[1]):.0f} dt={float(r[2]):.0f}")
P("\n## Clamp check (operator arms): minimum precipitate density seen before each operator call, vs 1e-12 of the smallest total density in the domain\n")
for a in ["substep", "semilag"]:
    rows = T[a]; mins = [min(float(r[20]), float(r[21]), float(r[22])) for r in rows]
    st = torch.load(f"{R}/{a}/state_end.pt", map_location="cpu", weights_only=True)
    g = 3; rho_min = min(float((d["hydro_u"][0, g:-g, g:-g, g:-g] + d["hydro_u"][5:, g:-g, g:-g, g:-g].sum(0)).min()) for d in st)
    wmin = min(float(d["hydro_w"][0, g:-g, g:-g, g:-g].min()) for d in st)
    P(f"- {a}: most negative density over the run {min(mins):.3e} kg/m^3; smallest total density anywhere at day end {rho_min:.3e} (hydro_w rho min {wmin:.3e}); ratio {abs(min(mins))/rho_min:.1e} (threshold 1e-12); steps with any negative {S[a].get('negative_steps')}/{S[a]['steps']}; clamped mass {S[a].get('clamped_mass')}")
P("\n## Step sizes with reactions on vs the kinetics-off clean run (settling off, advection_cfl 1)\n")
c = [l.split() for l in open("../jupiter_vstep/runs_clean/f15_sedoff_adv1/run.log") if l.startswith("DIAG")]
cdt = [float([x for x in l if x.startswith("dt=")][0][3:]) for l in c]
dts = [float(r[2]) for r in T["noop"]]
P(f"- kinetics off: {len(cdt)} steps, x1 binds 29, min dt {min(cdt):.0f}; reactions on (noop): {len(dts)} steps, x1 binds {sum(1 for r in T['noop'] if abs(float(r[3])-float(r[4]))/float(r[3])<5e-3)}, min dt {min(dts):.0f} (cycle {dts.index(min(dts))+1}); max |dt difference| over the first {min(len(cdt),len(dts))} steps {max(abs(x-y) for x,y in zip(cdt,dts)):.0f} s")
open(f"{R}/table.md", "w").write("\n".join(out)); print("\n".join(out))
