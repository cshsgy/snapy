"""Reproduce Cheng's agent's finding-2 numbers: r1 chain form (SSPRK(4,3) Shu-Osher
half steps) with each half step's fast part integrated EXACTLY from the previous
state (slow forcing frozen), and the S table of r2 section 7.2 recomputed."""
import numpy as np, importlib.util
import os
spec = importlib.util.spec_from_file_location('sr', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stab_restart.py')); sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)

def chain_exact_step(theta, M, Cdt, slow_on=True):
    L, Lf, Ls = sr.operators(theta, M)
    if not slow_on:
        Ls = np.zeros((2, 2), dtype=complex)
    G = np.zeros((2, 2), dtype=complex)
    h = 0.5 * Cdt
    for col in range(2):
        q0 = np.zeros(2, dtype=complex); q0[col] = 1.
        def FE(q):
            return sr.fast_exact(q, -(Ls @ q), Lf, h)
        u1 = FE(q0); u2 = FE(u1); u3 = (2/3) * q0 + (1/3) * FE(u2); u4 = FE(u3)
        G[:, col] = u4
    return G

th = 2 * np.pi / 48.
w = np.array([1., 1.]) / np.sqrt(2.)
for C in (8.4, 16.8):
    G = chain_exact_step(th, 0., C, slow_on=False)
    print(f"chain, slow off, exact fast, C={C}: |G w+| per step = {np.abs((G @ w) @ w.conj()):.3f}")
for rho in (6, 12):
    C = 1.4 * rho
    steps = max(1, int(round(48. / C)))
    G = chain_exact_step(th, 0., C, slow_on=True)
    a = np.abs((np.linalg.matrix_power(G, steps) @ w) @ w.conj())
    print(f"chain, full operators, M=0, rho={rho} (C={C}): 48dx amplitude after one period ({steps} steps) = {a:.3f}")
print()
T_stage, T_once, T_sub = 0.2202, 0.0016, 0.0048
for name, M, rho in (("ice giant", 0.29, 4.4), ("channel R4.2", 0.31, 4.2), ("channel R8.3", 0.14, 8.3), ("jupiter rho6", 0.0, 6.0)):
    C0 = 1.4 / (1 + M); Crun = rho * C0
    for dim, fac in (("1D", 1.), ("2D", np.sqrt(2.))):
        n = int(np.ceil(fac * Crun / (0.81 * 0.83)))
        S = 4 * rho * T_stage / (4 * T_stage + 4 * T_once + 3 * n * T_sub)
        Tsub_max = (2 * rho * T_stage - 4 * T_stage - 4 * T_once) / (3 * n)
        print(f"{name:13s} {dim} n={n:2d} substeps/step={3*n:3d} S={S:.2f}  T_sub for S=2: {Tsub_max*1e3:.1f} ms (margin over measured {Tsub_max/T_sub:.1f}x)")
