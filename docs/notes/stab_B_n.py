"""Round 3 step 0(a): the substep count n that variant B (fast = full upwind5/Godunov
acoustic operator at rest, slow = advective residual) needs with the ice-giant wind
(M 0.29) at rho 3.0 and 3.3, from the 2D restart-form model of docs/notes/stab_restart_2d.py.
C_big = rho * 1.4/(1+M) (the control runs at cfl 1.4 on (|u|+c) dt/dx). Two readings:
raw (stable at C_big itself) and at the control's margin 0.81 (stable at C_big/0.81),
the rule used for n in round 2. Usage: python -I stab_B_n.py <path to docs/notes>  (fill-in points for odd n in stab_B_n.out)"""
import sys, os, importlib.util, numpy as np
notes = sys.argv[1]
spec = importlib.util.spec_from_file_location('s2', os.path.join(notes, 'stab_restart_2d.py'))
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
orig = s2.operators
def ops_B(tx, ty, M):
    L, Lf, Ls = orig(tx, ty, M)
    L0, _, _ = orig(tx, ty, 0.)
    return L, L0, L - L0
s2.operators = ops_B
M, tol = 0.29, 1e-6
for rho in (3.0, 3.3):
    C = rho * 1.4 / (1. + M)
    for label, Cq in (("raw", C), ("margin 0.81", C / 0.81)):
        found = None
        for n in list(range(8, 33, 2)) + [36, 40, 48, 56, 64]:
            r = s2.max_rho(M, Cq, 'fb', n)
            print(f"rho={rho} C_big={C:.3f} {label}: C_test={Cq:.3f} n={n} max rho={r:.6f}", flush=True)
            if r <= 1 + tol:
                found = n; break
        print(f"RESULT rho={rho} {label}: minimal n = {found}", flush=True)
r = s2.max_rho(M, 3.3 * 1.4 / 1.29 / 0.81, 'exact')
print(f"exact-fast at rho 3.3 margin C={3.3*1.4/1.29/0.81:.3f}: max rho={r:.6f}", flush=True)
