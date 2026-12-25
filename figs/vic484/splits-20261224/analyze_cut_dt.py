"""Stage-2 species cut at 57/58 per dt (Xi 1798157470): for each cycle-76 single step (filter off) the H2O and NH3(s) cut at the 57/58 face at stage 2,
the dry transfer through that face divided by the donor's dry mass entering the stage, and the density change at 57 for each stage (stage net minus the RK average).
python analyze_cut_dt.py <start_state> <b> <k> <j> <dt1:fluxdir1> [<dt2:fluxdir2> ...]"""
import sys, torch
ng = 3; start, b, k, j = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); ICY = 5; names = {0: "H2O", 4: "NH3(s)"}
st = torch.load(start, map_location="cpu", weights_only=True); u_start = st[b]["hydro_u"].double()[:, ng + k, ng + j, :]
W = [1.0, 0.25, 2 / 3]
print("| dt (s) | stage | density change at 57 (net - RK avg) | dry transfer 57->58 / donor dry mass entering | H2O cut at the 57/58 face (kg/m3, % of request) | NH3(s) cut (kg/m3, %) |"); print("|---|---|---|---|---|---|")
for arg in sys.argv[5:]:
    dt, fd = arg.split(":"); dt = float(dt); uin = [u_start]
    for s in range(3):
        D = torch.load(f"{fd}/flux_c76_r0_s{s}.pt", map_location="cpu", weights_only=True)[b]
        mc = D["icorr.mass_corr"].double()[:, ng + k, ng + j, :]; V = D["coord.volume"].double()[ng + k, ng + j, :] if s == 0 else V; A = D["coord.area1"].double()[ng + k, ng + j, :] if s == 0 else A
        K = D["K_vic_mass_dry_1"].double()[0, ng + k, ng + j, :]
        u = uin[s]; u_end = D["hydro_u"].double()[:, ng + k, ng + j, :]; uin.append(u_end); tot = u[0] + u[ICY:].sum(0)
        l57 = ng + 57; f = ng + 58  # the face between 57 and 58
        ch = float(u_end[0, l57] - u[0, l57]) - (0.0 if s == 0 else (0.75 if s == 1 else 1 / 3) * float(u_start[0, l57] - u[0, l57]))
        M = float(mc[1, f]); donor = f - 1 if M > 0 else f; q_dry = float(K[f] * A[f] * dt); dry_mass_donor = float(u[0, donor] * V[donor]); ratio = q_dry / dry_mass_donor
        cuts = []
        for n in (0, 4):
            def req(ff):
                MM = float(mc[1, ff]); d = ff - 1 if MM > 0 else ff; return MM * float(u[ICY + n, d] / tot[d])
            inc = float(mc[ICY + n, l57] * V[l57]); dreq = req(l57) - req(l57 + 1); res = inc - dreq  # the cell-57 residual = the face cut (the 56/57 face is uncut)
            rq = req(f); cuts.append(f"{res / float(V[l57]):+.3e} ({(res / rq * 100 if rq else float('nan')):+.1f} %)")
        print(f"| {dt:g} | {s} | {ch:+.4e} | {ratio:+.4f} (donor {donor - ng}) | {cuts[0]} | {cuts[1]} |")
