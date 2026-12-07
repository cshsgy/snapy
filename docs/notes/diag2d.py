import numpy as np, importlib.util, os
spec = importlib.util.spec_from_file_location('s2', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stab_restart_2d.py')); s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
def worst(M, C, mode, n=8, nth=25):
    best = (0., None)
    for tx in np.linspace(0., np.pi, nth):
        for ty in np.linspace(0., np.pi, nth):
            if tx == 0. and ty == 0.: continue
            r = np.max(np.abs(np.linalg.eigvals(s2.step(tx, ty, M, C, mode, n))))
            if r > best[0]: best = (r, (tx, ty))
    return best
for M in (0.05, 0.1, 0.2, 0.29):
    r, th = worst(M, 0.5, 'exact')
    print(f"M={M:.2f} C=0.5 exact-fast: max rho={r:.4f} at (tx,ty)=({th[0]:.2f},{th[1]:.2f})", flush=True)
# isolate: no transverse advection of v in x
orig = s2.operators
def ops_no_vadv(tx, ty, M):
    L, Lf, Ls = orig(tx, ty, M)
    Lx_v = s2.upwind5_speed(tx, M)
    L2 = L.copy(); L2[2, 2] -= Lx_v
    return L2, Lf, L2 - Lf
s2.operators = ops_no_vadv
r, th = worst(0.29, 0.5, 'exact'); print(f"M=0.29 C=0.5 exact-fast, v advection removed: max rho={r:.4f} at ({th[0]:.2f},{th[1]:.2f})", flush=True)
s2.operators = orig
# 1D limit sanity: ty = 0 only
def worst_1d(M, C, mode):
    return max(np.max(np.abs(np.linalg.eigvals(s2.step(tx, 0., M, C, mode, 8)))) for tx in np.linspace(0.01, np.pi, 61))
print(f"M=0.29 C=0.5 exact-fast, ty=0 only (1D): max rho={worst_1d(0.29, 0.5, 'exact'):.4f}")
print(f"M=0.29 C=0.5 exact-fast, tx=0 only: max rho={max(np.max(np.abs(np.linalg.eigvals(s2.step(0., ty, 0.29, 0.5, 'exact')))) for ty in np.linspace(0.01, np.pi, 61)):.4f}")
