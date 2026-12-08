"""Usage: python -I stab_B_amp.py <path to docs/notes>
criterion (iii) for variant B in the 1D model: 48 dx right-moving acoustic mode
amplitude after one period, control at C0 = 1.4/(1+M) vs B restart form at
C_big = rho C0, FB n substeps (fast = full upwind5 acoustic operator at rest)."""
import sys, os, importlib.util
spec = importlib.util.spec_from_file_location('s1', os.path.join(sys.argv[1], 'stab_restart.py'))
s1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s1)
orig = s1.operators
def ops_B(theta, M):
    L, Lf, Ls = orig(theta, M); L0, _, _ = orig(theta, 0.); return L, L0, L - L0
s1.operators = ops_B
M = 0.29; C0 = 1.4 / (1 + M)
a_c, st = s1.mode_amplitude_one_period(M, C0, 'control')
print(f"control M={M} C0={C0:.3f}: amplitude {a_c:.4f} over {st} steps", flush=True)
for rho in (3.0, 3.3):
    C = rho * C0
    a_ex, ste = s1.mode_amplitude_one_period(M, C, 'exact')
    print(f"B rho={rho} C={C:.3f}: exact-fast amplitude {a_ex:.4f} over {ste} steps, ratio {a_ex/a_c:.4f}", flush=True)
    for n in (6, 11, 12):
        a_fb, _ = s1.mode_amplitude_one_period(M, C, 'fb', n)
        print(f"B rho={rho} C={C:.3f} FB n={n}: amplitude {a_fb:.4f}, ratio to control {a_fb/a_c:.4f}", flush=True)
