"""(i-b) in the linear model: stability of the n = 1 forward restart form at small C,
and the accumulated difference to the control over a fixed window (N steps at C,
2N steps at C/2) for the 48 dx mode and over all wavenumbers."""
import numpy as np, importlib.util
import os
spec = importlib.util.spec_from_file_location('sr', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stab_restart.py')); sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
for M in (0., 0.29):
    print(f"M={M:.2f}: fe1 max rho over wavenumbers at C =", end='')
    for C in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 1.4):
        print(f" {C}:{sr.max_rho(M, C, 'fe1'):.4f}", end='')
    print(flush=True)
    th = 2 * np.pi / 48.
    for C in (0.1, 0.05):
        N = int(round(48. / ((1 + M) * C)))  # one period of the 48dx mode
        Gc = sr.step_restart(th, M, C, 'control'); Gf = sr.step_restart(th, M, C, 'fe1')
        w = np.array([1., 1.]) / np.sqrt(2.)
        dc = np.linalg.matrix_power(Gc, N) @ w; df = np.linalg.matrix_power(Gf, N) @ w
        print(f"  48dx mode, one period at C={C}: N={N} steps, |fe1 - control| = {np.max(np.abs(df - dc)):.3e}, per-step {np.max(np.abs(Gf - Gc)):.3e}", flush=True)
