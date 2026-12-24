"""Three-way split of the solve's density column (Jiheng 1798152560, Xi 1798152613): per stage, faces 55-61 and cells 55-60 of one column:
requested transfer M (icorr.mass_corr row IVX, mass/step, pre-clamp), the donor's dry fraction, the dry request M*fdry, the clamped dry transfer
q = K_vic_mass_dry_1[0] * A * dt (mass/step), whether the clamp acted (|q - request| beyond round-off, or the emptied flag MASS(IPR)); per cell:
solve density = div(q)/V, rest = div(request)/V, clamp part = solve - rest, all times the stage weight.  Energy: the solve's booked clamp work
from the gw_solve1 dumps (max over the stage's six blocks).  python analyze_clamp.py <dumpdir> <fluxdir> <cycle> <dt> <b> <k> <j>"""
import sys, glob, torch
ng = 3; dd, fd, cycle, dt, b, k, j = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
start = sys.argv[8]  # the saved state the step starts from: the donor's dry fraction comes from the conserved state ENTERING each stage
# (dry density over dry plus species densities), not from the hydro_w saved with the dump, which at the last stage is post-saturation
st = torch.load(start, map_location="cpu", weights_only=True); uin = [st[b]["hydro_u"].double()[:, ng + k, ng + j, :]]
W = [1.0, 0.25, 2 / 3]
def jload(f):
    m = torch.jit.load(f, map_location="cpu"); out = []
    for i in range(8):
        try: out.append(getattr(m, str(i)).double())
        except Exception: break
    return out
print(f"dt={dt:g} s, column (block {b}, k {k}, j {j}); faces f sit between cells f-1 and f, M > 0 moves mass up (donor f-1)")
for s in range(3):
    D = torch.load(f"{fd}/flux_c{cycle}_r0_s{s}.pt", map_location="cpu", weights_only=True)[b]
    w = D["hydro_w"].double()[:, ng + k, ng + j, :]; mc = D["icorr.mass_corr"].double()[:, ng + k, ng + j, :]; K = D["K_vic_mass_dry_1"].double()[0, ng + k, ng + j, :]
    A = D["coord.area1"].double()[ng + k, ng + j, :] if s == 0 else A; V = D["coord.volume"].double()[ng + k, ng + j, :] if s == 0 else V
    corr = D["icorr.corr"].double()[0, ng + k, ng + j, :]
    u = uin[s]; uin.append(D["hydro_u"].double()[:, ng + k, ng + j, :]); fdry_col = u[0] / (u[0] + u[5:].sum(0))
    req, cl, acted = {}, {}, {}
    for f in range(ng + 54, ng + 62):
        M = float(mc[1, f]); donor = f - 1 if M > 0 else f; fdry = float(fdry_col[donor])
        req[f] = M * fdry; cl[f] = float(K[f] * A[f] * dt)
        acted[f] = abs(cl[f] - req[f]) > 1e-9 * max(abs(req[f]), 1.0)
    print(f"\n### stage {s}: faces (mass/step, kg)")
    print("| face | M requested | donor dry fraction | dry request | clamped dry transfer | difference | clamp acted | donor emptied flag |"); print("|---|---|---|---|---|---|---|---|")
    for f in range(ng + 55, ng + 62):
        M = float(mc[1, f]); donor = f - 1 if M > 0 else f
        print(f"| {f - ng} | {M:+.4e} | {float(fdry_col[donor]):.5f} | {req[f]:+.4e} | {cl[f]:+.4e} | {cl[f] - req[f]:+.2e} | {'YES' if acted[f] else 'no'} | {float(mc[2, donor]):g} |")
    print(f"\n### stage {s}: cells, density (kg/m3, stage weight {W[s]:.3f} applied)")
    print("| level | solve W*corr(dry) | from clamped transfers | from requested transfers (rest) | clamp part | clamp acted on a face of the cell |"); print("|---|---|---|---|---|---|")
    for L in range(55, 61):
        l = ng + L; so = W[s] * float(corr[l]); dcl = W[s] * (cl[l] - cl[l + 1]) / float(V[l]); dre = W[s] * (req[l] - req[l + 1]) / float(V[l])
        print(f"| {L} | {so:+.5e} | {dcl:+.5e} | {dre:+.5e} | {dcl - dre:+.2e} | {'YES' if acted[l] or acted[l + 1] else 'no'} |")
    sol = sorted(glob.glob(f"{dd}/gw_solve1_*.pt"), key=lambda p: int(p.split("_")[-1][:-3]))
    cand = [sol[n] for n in range(len(sol)) if n // 6 == s]
    if cand:
        pw = max(float(jload(f)[0].abs().max()) for f in cand); cw = max(float(jload(f)[1].abs().max()) for f in cand)
        print(f"energy: the solve's booked projection work max |{pw:.2e}| and clamp work max |{cw:.2e}| J/m3 over the stage's six blocks (all cells)")
