"""Step-1 split with the species offset put back into the energy column (Xi 1798150443): for column (block b, k, j), levels 55-60, per stage:
density, vertical momentum and energy: explicit part W*du0 (energy: + W*offset(du_explicit)), solve part W*corr (energy row of icorr.corr already carries offset(corr)),
and the stage change (minus the RK average); residual = change - explicit - solve. python analyze_split_off.py <dumpdir> <fluxdir> <cycle> <start_state> <dt> <b> <k> <j>"""
import sys, glob, torch
ng = 3; dd, fd, cycle, start, dt, b, k, j = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
def jload(f):
    m = torch.jit.load(f, map_location="cpu"); out = []
    for i in range(8):
        try: out.append(getattr(m, str(i)).double())
        except Exception: break
    return out
def col(t):
    kk = ng + k if t.shape[0] == 54 else k; jj = ng + j if t.shape[1] == 54 else j; off = ng if t.shape[-1] == 106 else 0
    return t[kk, jj, off:off + 100]
st = torch.load(start, map_location="cpu", weights_only=True)
D = [torch.load(f"{fd}/flux_c{cycle}_r0_s{s}.pt", map_location="cpu", weights_only=True)[b] for s in range(3)]
rows = {"density": 0, "x1 momentum": 1, "energy": 4}; drow = {"density": 0, "x1 momentum": 1, "energy": 2}
us = [st[b]["hydro_u"].double()[:, ng + k, ng + j, ng:ng + 100]] + [x["hydro_u"].double()[:, ng + k, ng + j, ng:ng + 100] for x in D]
W = [1.0, 0.25, 2 / 3]; offs = sorted(glob.glob(f"{dd}/gw_off_*.pt"), key=lambda p: int(p.split("_")[-1][:-3]))
print(f"dt={dt:g} s, column (block {b}, k {k}, j {j}), levels 55-60; stage terms are W_s * (du0 / corr) with W = 1, 1/4, 2/3; energy explicit includes the species offset")
for s in range(3):
    rem_e = (us[s + 1][4] - us[s][4]) - (0.0 if s == 0 else (0.75 if s == 1 else 1 / 3) * (us[0][4] - us[s][4])) - W[s] * (D[s]["icorr.du0"].double()[2, ng + k, ng + j, ng:ng + 100] + D[s]["icorr.corr"].double()[2, ng + k, ng + j, ng:ng + 100])
    cand = [n for n in range(len(offs)) if n // 6 == s]; best = min(cand, key=lambda n: float((rem_e - W[s] * col(jload(offs[n])[0])).abs().max())); oin = col(jload(offs[best])[0])
    print(f"\n### stage {s} (offset dump {best}, closes to {float((rem_e - W[s] * oin).abs().max()):.1e})")
    print("| level | row | explicit W*du0 | solve W*corr | stage change (- RK avg) | residual |"); print("|---|---|---|---|---|---|")
    for L in (55, 56, 57, 58, 59, 60):
        for name, r in rows.items():
            du0 = float(D[s]["icorr.du0"].double()[drow[name], ng + k, ng + j, ng + L]); corr = float(D[s]["icorr.corr"].double()[drow[name], ng + k, ng + j, ng + L])
            ex = W[s] * du0 + (W[s] * float(oin[L]) if name == "energy" else 0.0); so = W[s] * corr
            ch = float(us[s + 1][r, L] - us[s][r, L]) - (0.0 if s == 0 else (0.75 if s == 1 else 1 / 3) * float(us[0][r, L] - us[s][r, L]))
            print(f"| {L} | {name} | {ex:+.5e} | {so:+.5e} | {ch:+.5e} | {ch - ex - so:+.1e} |")
# whole step
print("\n### whole step (end - start)")
print("| level | row | start | end | change |"); print("|---|---|---|---|---|")
for L in (55, 56, 57, 58, 59, 60):
    for name, r in rows.items(): print(f"| {L} | {name} | {float(us[0][r, L]):.6e} | {float(us[3][r, L]):.6e} | {float(us[3][r, L] - us[0][r, L]):+.5e} |")
