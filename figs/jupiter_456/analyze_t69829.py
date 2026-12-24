"""Per-layer precipitate at the semi-Lagrangian abort time (t = 69829.04 s) for all five arms."""
import json, os
sp = ["H2O(l,p)", "NH3(s,p)", "NH4SH(s,p)"]
P = {"semilag": json.load(open("runs_b/semilag/profiles.json"))}
S = {"semilag": json.load(open("runs_b/semilag/summary.json"))}
for a in ["native_ctl045", "native_f15", "noop", "substep"]:
    f = f"runs_diag81/t69829_{a}/profiles.json"
    if os.path.exists(f): P[a] = json.load(open(f)); S[a] = json.load(open(f"runs_diag81/t69829_{a}/summary.json"))
out = ["## Per-layer precipitate at t = 69829 s (0.808 day, the semi-Lagrangian abort time), all five arms\n"]
for k in sp:
    out.append(f"\n### {k}\n| arm | t_end | total kg | peak level | levels holding 90% | rel L1 vs native_f15 | shifted up one level | rel L1 vs substep |\n|---|---|---|---|---|---|---|---|")
    ref = P.get("native_f15", {}).get("species", {}).get(k); sub = P.get("substep", {}).get("species", {}).get(k)
    for a in ["native_ctl045", "native_f15", "noop", "substep", "semilag"]:
        if a not in P: out.append(f"| {a} | - | (run pending) |"); continue
        p = P[a]["species"][k]; tot = sum(p); n = len(p); pk = max(range(n), key=lambda i: p[i])
        order = sorted(range(n), key=lambda i: -p[i]); acc = 0; band = []
        for i in order:
            band.append(i); acc += p[i]
            if acc >= 0.9 * tot: break
        l1 = lambda q, r: sum(abs(x - y) for x, y in zip(q, r)) / max(sum(r), 1e-300) if r else float("nan")
        out.append(f"| {a} | {S[a]['t_end']:.0f} | {tot:.3e} | {pk} | {min(band)}-{max(band)} | {l1(p, ref):.2f} | {l1([0.0]+p[:-1], ref):.2f} | {l1(p, sub):.2f} |")
open("runs_diag81/table_t69829.md", "w").write("\n".join(out)); print("\n".join(out))
