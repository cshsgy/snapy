"""Variant of stab_restart.py: the fast operator is the CENTRED acoustic flux
(no HLLC jump dissipation), as in KSD2007, so the slow residual L - L_fast keeps
the upwind5 dissipation; the forward-backward substeps are damped only by the
KSD eq. 19 forward centring beta. Reports stability vs n and the 48 dx amplitude."""
import numpy as np, importlib.util
import os
spec = importlib.util.spec_from_file_location('sr', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stab_restart.py')); sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)

_orig_operators = sr.operators
def operators_centred(theta, M):
    L, Lf, Ls = _orig_operators(theta, M)
    Lfc = np.array([[0, 1], [1, 0]]) * (1j * np.sin(theta))
    return L, Lfc, L - Lfc
sr.operators = operators_centred

if __name__ == "__main__":
    print("centred fast flux (no jump dissipation), restart form, FB substeps")
    for beta in (0., 0.1, 0.2):
        for M in (0., 0.29):
            line = f" beta={beta:.1f} M={M:.2f}:"
            for n in (4, 8, 16):
                C = sr.max_stable_C(M, 'fb', n, beta)
                line += f"  n={n}: C_max={C:5.2f} (per-substep {C/n:.2f})"
            print(line, flush=True)
    print("centred fast flux, exact fast integration: max stable C")
    for M in (0., 0.29):
        print(f"  M={M:.2f}: C_max={sr.max_stable_C(M, 'exact'):.2f}", flush=True)
    print("48 dx amplitude after one period, centred fast flux, beta=0.1")
    for M, C, n in ((0.29, 4.78, 8), (0.0, 8.4, 13), (0.14, 10.19, 16)):
        a_c, _ = sr.mode_amplitude_one_period(M, 1.4 / (1 + M), 'control')
        a_f, _ = sr.mode_amplitude_one_period(M, C, 'fb', n, 0.1)
        print(f"  M={M:.2f} C={C:.2f} n={n}: control {a_c:.4f} fb {a_f:.4f} ratio {a_f/a_c:.4f}", flush=True)
