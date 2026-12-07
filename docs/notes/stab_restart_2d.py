"""2D linear stability of the control (rk3s4, dimension-by-dimension upwind5 on
the characteristics of each direction, Godunov flux) and of the restart-form
multirate scheme (section 3.2 of draft r2) with forward-backward substeps of the
HLLC-dissipative fast operator in x and y. State q = (p/(rho0 c), u, v), mean
flow U = M c along x, dx = dy = 1, time unit dx/c.
  L_x: characteristics p +- u at speeds M +- 1 (upwind5 each), v advected at M (upwind5)
  L_y: characteristics p +- v at speeds +- 1 (upwind5 each), u not moved in y
  L_fast = centred acoustic in x and y plus the Godunov dissipation (1/2) d2 on
           the acoustic rows of each direction;  L_slow = L - L_fast.
Restart form: stages from u0 over c_i dt with forcing sum_j (a_ij/c_i)(-L_slow Y_j);
fast integration exact (expm) or n forward-backward substeps per unit dt
(n_i = ceil(n c_i) per stage): u, v forward in the pressure gradient (+ own
dissipation), p backward in the divergence of the updated u, v (+ dissipation).
Usage: python -I stab_restart_2d.py"""
import numpy as np
from scipy.linalg import expm

C_RK = np.array([0., .5, 1., .5])
A_RK = np.array([[0, 0, 0, 0], [.5, 0, 0, 0], [.5, .5, 0, 0], [1 / 6, 1 / 6, 1 / 6, 0]])
B_RK = np.array([1 / 6, 1 / 6, 1 / 6, .5])

def upwind5(theta, direction):
    c = np.array([-2, 15, -60, 20, 30, -3]) / 60.
    off = np.array([-3, -2, -1, 0, 1, 2])
    if direction < 0:
        c = -c[::-1]; off = -off[::-1]
    return np.sum(c * np.exp(1j * off * theta))

def upwind5_speed(theta, a):
    """symbol of a d/dx with upwind5 biased by the sign of a (a = 0 -> 0)"""
    if a == 0.:
        return 0.
    return a * upwind5(theta, +1 if a > 0 else -1)

def operators(tx, ty, M):
    # L_x in (p,u,v): characteristics w+- = (p +- u)/sqrt2
    T = np.array([[1, 1, 0], [1, -1, 0], [0, 0, np.sqrt(2.)]]) / np.sqrt(2.)  # (p,u,v)->(w+,w-,v)
    Lw = np.diag([upwind5_speed(tx, M + 1.), upwind5_speed(tx, M - 1.), upwind5_speed(tx, M)])
    Lx = T @ Lw @ T   # T is its own inverse
    # L_y: characteristics (p +- v)/sqrt2 at +-1, u untouched
    Ty = np.array([[1, 0, 1], [0, np.sqrt(2.), 0], [1, 0, -1]]) / np.sqrt(2.)  # (p,u,v)->(z+,u,z-)
    Lz = np.diag([upwind5_speed(ty, 1.), 0., upwind5_speed(ty, -1.)])
    Ly = Ty @ Lz @ Ty
    L = Lx + Ly
    d1x, d1y = 1j * np.sin(tx), 1j * np.sin(ty)
    kx, ky = -0.5 * (2. * (np.cos(tx) - 1.)), -0.5 * (2. * (np.cos(ty) - 1.))
    Lf = np.array([[kx + ky, d1x, d1y], [d1x, kx, 0.], [d1y, 0., ky]], dtype=complex)
    return L, Lf, L - Lf

def fast_exact(v0, F, Lf, h):
    """exact solution of v' = -Lf v + F over h via the augmented exponential
    (no inversion of Lf, which is singular for axis-aligned waves)."""
    if h == 0.: return v0
    A = np.zeros((6, 6), dtype=complex)
    A[:3, :3] = -Lf; A[:3, 3:] = np.eye(3)
    E = expm(A * h)
    return E[:3, :3] @ v0 + E[:3, 3:] @ F

def fast_fb(v, F, Lf, h, n):
    if h == 0.: return v
    tau = h / n
    for _ in range(n):
        p, u, w = v
        u_new = u + tau * (-(Lf[1, 0] * p + Lf[1, 1] * u) + F[1])
        w_new = w + tau * (-(Lf[2, 0] * p + Lf[2, 2] * w) + F[2])
        p_new = p + tau * (-(Lf[0, 0] * p + Lf[0, 1] * u_new + Lf[0, 2] * w_new) + F[0])
        v = np.array([p_new, u_new, w_new])
    return v

def step(tx, ty, M, Cdt, mode, n=1):
    L, Lf, Ls = operators(tx, ty, M)
    G = np.zeros((3, 3), dtype=complex)
    for col in range(3):
        u0 = np.zeros(3, dtype=complex); u0[col] = 1.
        Y = [u0]
        if mode == 'control':
            for i in range(1, 4):
                Y.append(u0 + Cdt * sum(A_RK[i, j] * (-(L @ Y[j])) for j in range(i)))
            out = u0 + Cdt * sum(B_RK[j] * (-(L @ Y[j])) for j in range(4))
        else:
            def integrate(h, F):
                if mode == 'exact': return fast_exact(u0, F, Lf, h)
                return fast_fb(u0, F, Lf, h, max(1, int(np.ceil(n * h / Cdt))))
            for i in range(1, 4):
                F = sum((A_RK[i, j] / C_RK[i]) * (-(Ls @ Y[j])) for j in range(i))
                Y.append(integrate(C_RK[i] * Cdt, F))
            F = sum(B_RK[j] * (-(Ls @ Y[j])) for j in range(4))
            out = integrate(Cdt, F)
        G[:, col] = out
    return G

def max_rho(M, Cdt, mode, n=1, nth=33):
    r = 0.
    ths = np.linspace(0., np.pi, nth)
    for tx in ths:
        for ty in ths:
            if tx == 0. and ty == 0.: continue
            r = max(r, np.max(np.abs(np.linalg.eigvals(step(tx, ty, M, Cdt, mode, n)))))
    return r

def max_stable_C(M, mode, n=1, tol=1e-6, Cmax=40., prec=0.02):
    lo, hi = 0., 0.25
    while hi <= Cmax and max_rho(M, hi, mode, n) <= 1 + tol:
        lo, hi = hi, 2 * hi
    if hi > Cmax: return lo
    while hi - lo > prec:
        mid = 0.5 * (lo + hi)
        if max_rho(M, mid, mode, n) <= 1 + tol: lo = mid
        else: hi = mid
    return lo

if __name__ == "__main__":
    # tolerance 1e-6 per step: the restart form carries a neutral advected mode
    # whose spectral radius sits at 1 + O(1e-8) in floating point
    for n in (11, 12):
        print(f"M=0.29 C=4.78 (ice giant) FB n={n}: max rho = {max_rho(0.29, 4.78, 'fb', n):.4f}", flush=True)
    for M in (0., 0.29):
        print(f"M={M:.2f} control 2D: C_max={max_stable_C(M, 'control'):.2f}", flush=True)
    for M in (0., 0.29):
        print(f"M={M:.2f} restart exact-fast 2D: C_max={max_stable_C(M, 'exact'):.2f}", flush=True)
    for M in (0., 0.29):
        for n in (8, 12, 16):
            C = max_stable_C(M, 'fb', n)
            print(f"M={M:.2f} restart FB 2D n={n}: C_max={C:.2f} per-substep={C/n:.3f}", flush=True)
