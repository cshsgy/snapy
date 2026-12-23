"""Rates for experiment 3 from exp3/out_bands34.json (heights are radii in that record; the
surface radius is 6371.23 km as in out_refit_bands.json).  Band-power excess with the control
interpolated in time, levels >= 20 km, log-linear fit in the filter arm's step count.
Usage: python rates34.py <bands34_json> <refit_bands_json> <out_json>"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); zref = np.array(json.load(open(sys.argv[2]))["z_km"])
C, F = d["ctl"], d["filt"]; tc = np.array([r["t"] for r in C]); tf = np.array([r["t"] for r in F]); cyc = np.array([r["cycle"] for r in F]); H = len(F)
hi = zref >= 20.0; assert hi.sum() == 9, hi.sum()
def fit(c, a):
    sel = a > 0
    return float(100 * (np.exp(np.polyfit(c[sel], np.log(a[sel]), 1)[0]) - 1)) if sel.sum() > 3 else None
def series(get):
    pc = np.array([get(r) ** 2 for r in C])[:, hi].mean(axis=1); pf = np.array([get(r) ** 2 for r in F])[:, hi].mean(axis=1)
    return np.sqrt(np.maximum(pf - np.interp(tf, tc, pc), 0))
W1 = (np.arange(H) >= 6) & (np.arange(H) <= 42); W2 = (np.arange(H) >= 36) & (np.arange(H) <= 47)
rates = {}
def getter(name, b, bk=None):
    src = (lambda r, n: np.array(r["levels"][n][b])) if bk is None else (lambda r, n: np.array(r["panel"][n][b][bk]))
    return (lambda r: np.sqrt(src(r, "u2") ** 2 + src(r, "u3") ** 2)) if name == "uh" else (lambda r: src(r, name))
for name in ("w", "T", "p", "uh"):
    for b in ("3cell", "3cell_x", "3cell_y", "5cell", "5cell_x", "5cell_y", "2cell", "2cell_x", "2cell_y"):
        ex = series(getter(name, b)); rates[f"{name}/{b}"] = {"h6-42": fit(cyc[W1], ex[W1]), "h36-47": fit(cyc[W2], ex[W2]), "ex_h36-47": float(ex[36:48].mean()), "ex_h24": float(ex[24]), "dropped": int((ex[6:43] == 0).sum())}
    for b in ("5cell", "3cell"):
        for bk in range(6):
            ex = series(getter(name, b, bk)); rates[f"{name}/{b}/panel{bk}"] = {"h6-42": fit(cyc[W1], ex[W1]), "h36-47": fit(cyc[W2], ex[W2]), "ex_h36-47": float(ex[36:48].mean())}
json.dump({"z_km": zref.tolist(), "levels_used": [int(k) for k in np.where(hi)[0]], "rates": rates}, open(sys.argv[3], "w"), indent=1)
f = lambda v: "  na " if v is None else f"{v:5.2f}"
print("band-power excess rates, % per filter step, levels >= 20 km (h6-42 | h36-47 | mean excess h36-47)")
for name in ("w", "T", "p", "uh"):
    print(name, " ".join(f"{b}:{f(rates[f'{name}/{b}']['h6-42'])}|{f(rates[f'{name}/{b}']['h36-47'])}|{rates[f'{name}/{b}']['ex_h36-47']:.2e}" for b in ("3cell", "3cell_x", "3cell_y", "5cell", "5cell_x", "5cell_y", "2cell")))
print("per panel (0,1,2,4 equatorial; 3 north polar; 5 south polar), h6-42 | mean excess h36-47")
for name in ("w", "T", "p", "uh"):
    for b in ("5cell", "3cell"):
        print(name, b, " ".join(f"p{k}:{f(rates[f'{name}/{b}/panel{k}']['h6-42'])}|{rates[f'{name}/{b}/panel{k}']['ex_h36-47']:.2e}" for k in range(6)))
