"""Variant B (fast = the full upwind5/Godunov acoustic operator at rest, frozen;
slow = the advective residual): 2D stability of the restart form, exact and FB."""
import numpy as np, importlib.util, os
spec = importlib.util.spec_from_file_location('s2', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stab_restart_2d.py')); s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
orig = s2.operators
def ops_B(tx, ty, M):
    L, Lf, Ls = orig(tx, ty, M)
    L0, _, _ = orig(tx, ty, 0.)
    return L, L0, L - L0
s2.operators = ops_B
for M in (0., 0.29):
    print(f"B: M={M:.2f} exact-fast C_max={s2.max_stable_C(M, 'exact'):.2f}", flush=True)
for M in (0., 0.29):
    for n in (8, 12, 16):
        C = s2.max_stable_C(M, 'fb', n)
        print(f"B: M={M:.2f} FB n={n}: C_max={C:.2f} per-substep={C/n:.3f}", flush=True)
for n in (12, 16, 20):
    print(f"B: M=0.29 C=4.78 FB n={n}: max rho={s2.max_rho(0.29, 4.78, 'fb', n):.4f}", flush=True)
# the bare B substep (slow off): per-substep FB limit of the high-order acoustic operator
def ops_B_slowoff(tx, ty, M):
    L0, _, _ = orig(tx, ty, 0.)
    return L0, L0, np.zeros((3, 3), dtype=complex)
s2.operators = ops_B_slowoff
C = s2.max_stable_C(0., 'fb', 8)
print(f"B bare substep (slow off) FB n=8: C_max={C:.2f} per-substep={C/8:.3f}", flush=True)
