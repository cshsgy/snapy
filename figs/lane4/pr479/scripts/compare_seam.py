# bitwise comparison of two seam_state_l4.py states (per panel: hydro_u, scalar_s as stored, hydro_u_total)
import sys, torch, json
A = torch.load(sys.argv[1]); B = torch.load(sys.argv[2])
out = {"a": sys.argv[1].split("/")[-1], "b": sys.argv[2].split("/")[-1], "deck_same": A["deck_sha256"] == B["deck_sha256"], "panels": []}
allsame = True
for i, (pa, pb) in enumerate(zip(A["blocks"], B["blocks"])):
    row = {}
    for k in ("hydro_u", "scalar_s", "hydro_u_total"):
        same = bool(torch.equal(pa[k], pb[k])); d = float((pa[k].double() - pb[k].double()).abs().max())
        row[k] = {"bitwise": same, "max_abs_diff": d}; allsame = allsame and same
    out["panels"].append(row)
out["all_bitwise"] = allsame
print(json.dumps(out, indent=1) if "-v" in sys.argv else f"{out['a']} vs {out['b']}: deck_same={out['deck_same']} all_bitwise={allsame} " + "; ".join(f"panel{i}: " + ",".join(f"{k} {'=' if r[k]['bitwise'] else r[k]['max_abs_diff']:.3e}" if not r[k]['bitwise'] else f"{k} =" for k in r) for i, r in enumerate(out["panels"])))
