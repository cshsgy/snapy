import numpy as np, importlib.util, os
spec = importlib.util.spec_from_file_location('s2', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stab_restart_2d.py')); s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
orig = s2.operators
def worst(M, C, mode, n=8, nth=25):
    best = (0., None, None)
    for tx in np.linspace(0., np.pi, nth):
        for ty in np.linspace(0., np.pi, nth):
            if tx == 0. and ty == 0.: continue
            w, V = np.linalg.eig(s2.step(tx, ty, M, C, mode, n))
            k = int(np.argmax(np.abs(w)))
            if abs(w[k]) > best[0]: best = (abs(w[k]), (tx, ty), np.abs(V[:, k]) / np.linalg.norm(V[:, k]))
    return best
for (C, mode, n) in ((4.78, 'fb', 12), (1.0, 'exact', 1), (0.8, 'exact', 1)):
    r, th, vec = worst(0.29, C, mode, n)
    print(f"as designed: M=0.29 C={C} {mode} n={n}: max rho={r:.4f} at (tx,ty)=({th[0]:.2f},{th[1]:.2f}); |eigvec| (p,u,v)=({vec[0]:.2f},{vec[1]:.2f},{vec[2]:.2f})", flush=True)
# variant A: fast operator = centred acoustic only (no dissipation), slow keeps all upwind dissipation
def ops_centred(tx, ty, M):
    L, Lf, Ls = orig(tx, ty, M)
    d1x, d1y = 1j*np.sin(tx), 1j*np.sin(ty)
    Lfc = np.array([[0, d1x, d1y],[d1x, 0, 0],[d1y, 0, 0]], dtype=complex)
    return L, Lfc, L - Lfc
# variant B: fast operator = the acoustic part of the full upwind operator (frozen high-order acoustics), slow = advection only
def ops_consistent(tx, ty, M):
    L, Lf, Ls = orig(tx, ty, M)
    # full operator at M = 0 is purely acoustic with the upwind5 dissipation; take it as the fast part
    L0, _, _ = orig(tx, ty, 0.)
    return L, L0, L - L0
for name, ops in (("A centred fast", ops_centred), ("B high-order acoustic fast", ops_consistent)):
    s2.operators = ops
    for C in (0.8, 1.5, 3.0, 4.78):
        r, th, vec = worst(0.29, C, 'exact', 1)
        print(f"{name}: M=0.29 C={C} exact-fast: max rho={r:.4f} at ({th[0]:.2f},{th[1]:.2f}) vec=({vec[0]:.2f},{vec[1]:.2f},{vec[2]:.2f})", flush=True)
    s2.operators = orig
