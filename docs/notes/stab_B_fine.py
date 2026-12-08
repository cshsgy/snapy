"""Usage: python -I stab_B_fine.py <path to docs/notes>
Jiachen's finding 3: variant B's margin point (rho 3.0, C_big/0.81 = 4.020, M 0.29) on
finer wavenumber grids than the 33x33 of stab_B_n.py; and the raw point C 3.256."""
import sys, os, importlib.util
spec = importlib.util.spec_from_file_location('s2', os.path.join(sys.argv[1], 'stab_restart_2d.py'))
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
orig = s2.operators
def ops_B(tx, ty, M):
    L, Lf, Ls = orig(tx, ty, M); L0, _, _ = orig(tx, ty, 0.); return L, L0, L - L0
s2.operators = ops_B
M = 0.29; C0 = 1.4 / 1.29
for nth in (33, 65, 129):
    for C, n in ((3.0 * C0 / 0.81, 11), (3.0 * C0 / 0.81, 12), (3.0 * C0 / 0.81, 13), (3.0 * C0, 11), (3.0 * C0, 6)):
        r = s2.max_rho(M, C, 'fb', n, nth=nth)
        print(f"nth={nth} C={C:.3f} n={n} max rho={r:.7f}", flush=True)
