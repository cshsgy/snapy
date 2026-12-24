"""Species-cut check (Jiheng 1798153386): with full-row dumps (JV_DUMP_ALL_ROWS=1), compare at faces 55-61 of one column, per stage,
the species request M x y_n(donor) (y_n from the conserved state entering the stage: species density / total) with the applied species
transfer. The applied per-face species transfer is not stored; mass_corr rows ICY+n hold the species INCREMENTS per cell [density/step].
So the check is on cells: increment(n, i) * V vs (request(n, face i) - request(n, face i+1)); a cut anywhere in 55-61 shows as a residual.
python analyze_species_cut.py <fluxdir> <cycle> <start_state> <dt> <b> <k> <j>"""
import sys, torch
ng = 3; fd, cycle, start, dt, b, k, j = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
st = torch.load(start, map_location="cpu", weights_only=True); uin = [st[b]["hydro_u"].double()[:, ng + k, ng + j, :]]
ICY = 5
for s in range(3):
    D = torch.load(f"{fd}/flux_c{cycle}_r0_s{s}.pt", map_location="cpu", weights_only=True)[b]
    mc = D["icorr.mass_corr"].double()[:, ng + k, ng + j, :]; V = D["coord.volume"].double()[ng + k, ng + j, :] if s == 0 else V
    u = uin[s]; uin.append(D["hydro_u"].double()[:, ng + k, ng + j, :]); tot = u[0] + u[ICY:].sum(0)
    nspec = mc.shape[0] - ICY; worst = 0.0; worst_at = None
    print(f"\n### stage {s}: species increments vs requested transfers (cells 55-60), relative to the larger of the cell's two face requests")
    print("| level | species | increment*V (kg) | request div (kg) | residual | rel |"); print("|---|---|---|---|---|---|")
    for L in range(55, 61):
        l = ng + L
        for n in range(nspec):
            def req(f):
                M = float(mc[1, f]); donor = f - 1 if M > 0 else f
                return M * float(u[ICY + n, donor] / tot[donor])
            r_lo, r_hi = req(l), req(l + 1); inc = float(mc[ICY + n, l] * V[l]); res = inc - (r_lo - r_hi); scale = max(abs(r_lo), abs(r_hi), 1e-300)
            rel = abs(res) / scale
            if scale > 1.0 and rel > worst: worst, worst_at = rel, (L, n)
            if n in (0, 1, 4) and L in (56, 57, 58): print(f"| {L} | {n} | {inc:+.4e} | {r_lo - r_hi:+.4e} | {res:+.2e} | {rel:.1e} |")
    print(f"worst relative residual over cells 55-60 and all {nspec} species (requests above 1 kg): {worst:.2e} at {worst_at}")
