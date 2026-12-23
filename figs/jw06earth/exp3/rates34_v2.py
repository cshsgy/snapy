"""Per-panel rates for every band and direction half (Xi 1797988460), from exp3/out_bands34_v2.json.
Same excess, levels >= 20 km, same fits.  Usage: python rates34_v2.py <bands_v2_json> <refit_bands_json> <out_json>"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); zref = np.array(json.load(open(sys.argv[2]))["z_km"]); hi = zref >= 20.0; assert hi.sum() == 9
C, F = d["ctl"], d["filt"]; tc = np.array([r["t"] for r in C]); tf = np.array([r["t"] for r in F]); cyc = np.array([r["cycle"] for r in F]); H = len(F)
W1 = (np.arange(H) >= 6) & (np.arange(H) <= 42); W2 = (np.arange(H) >= 36) & (np.arange(H) <= 47)
def fit(c, a):
    sel = a > 0
    return float(100 * (np.exp(np.polyfit(c[sel], np.log(a[sel]), 1)[0]) - 1)) if sel.sum() > 3 else None
def series(get):
    pc = np.array([get(r) ** 2 for r in C])[:, hi].mean(axis=1); pf = np.array([get(r) ** 2 for r in F])[:, hi].mean(axis=1)
    return np.sqrt(np.maximum(pf - np.interp(tf, tc, pc), 0))
def getter(name, b, bk):
    src = lambda r, n: np.array(r["panel"][n][b][bk])
    return (lambda r: np.sqrt(src(r, "u2") ** 2 + src(r, "u3") ** 2)) if name == "uh" else (lambda r: src(r, name))
BANDS = ("3cell", "3cell_x", "3cell_y", "5cell", "5cell_x", "5cell_y", "2cell")
rates = {}
for name in ("w", "T", "p", "uh"):
    for b in BANDS:
        for bk in range(6):
            ex = series(getter(name, b, bk)); rates[f"{name}/{b}/panel{bk}"] = {"h6-42": fit(cyc[W1], ex[W1]), "h36-47": fit(cyc[W2], ex[W2]), "ex_h36-47": float(ex[36:48].mean())}
json.dump({"levels_used": [int(k) for k in np.where(hi)[0]], "rates": rates}, open(sys.argv[3], "w"), indent=1)
f = lambda v: " na " if v is None else f"{v:4.2f}"
print("per-panel rates, % per filter step, levels >= 20 km: h6-42 / h36-47  (panels 0,1,2,4 equatorial; 3 north polar; 5 south polar)")
for name in ("w", "T", "p", "uh"):
    for b in BANDS:
        r = [rates[f"{name}/{b}/panel{k}"] for k in range(6)]
        print(f"{name:2s} {b:7s} " + " ".join(f"p{k}:{f(r[k]['h6-42'])}/{f(r[k]['h36-47'])}" for k in range(6)))
