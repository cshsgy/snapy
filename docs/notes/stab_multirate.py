"""Linear stability of a multirate split-explicit version of rk3s4 (SSPRK(4,3))
for the 1D linearised acoustic-advection system
    q_t + U q_x + c S q_x = 0,   q = (p/(rho0 c), u),  S = [[0,1],[1,0]],
on a periodic uniform grid (dx = 1). Characteristics w+- = (q1 +- q2)/sqrt2 move
at U +- c. The control discretises the full flux with 5th-order upwind-biased
reconstruction on each characteristic (the WENO5 linear weights) and an upwind
(Godunov/HLLC) flux: L = sum over characteristics of (U +- c) * upwind5.
The multirate scheme splits L = L_slow + L_fast with L_fast the acoustic
operator on piecewise-constant perturbations: centred c S d1 plus the HLLC/Roe
dissipation (c/2) d2 per characteristic (|U| < c assumed), and L_slow = L - L_fast
exactly. rk3s4 in Shu-Osher form is a convex combination of forward-Euler steps
of size dt/2; each FE step is replaced by n forward-backward substeps of the
fast operator with the slow tendency of the stage state frozen as a forcing.
For n = 1 the substep is pure forward Euler (bit-exact reduction to rk3s4).
Everything is circulant, so per wavenumber theta the step is a 2x2 matrix G;
the scheme is stable when max_theta rho(G) <= 1 + tol.
Usage: python -I stab_multirate.py
"""
import numpy as np

SQ = np.sqrt(2.)
T = np.array([[1, 1], [1, -1]]) / SQ      # q -> w (characteristics), T = T^-1


def upwind5_symbol(theta, direction):
    """Symbol of the 5th-order upwind-biased flux difference (dx=1) for a wave
    moving in +direction: returns sigma with (d/dx f)_j ~ sigma * f_j."""
    # 5th order upwind (3 upwind, 2 downwind points) finite-difference form:
    # f_x ~ (-2 f_{j-3} + 15 f_{j-2} - 60 f_{j-1} + 20 f_j + 30 f_{j+1} - 3 f_{j+2}) / 60
    c = np.array([-2, 15, -60, 20, 30, -3]) / 60.
    off = np.array([-3, -2, -1, 0, 1, 2])
    if direction < 0:
        c = -c[::-1]
        off = -off[::-1]
    return np.sum(c * np.exp(1j * off * theta))


def d1_symbol(theta):
    return 1j * np.sin(theta)                 # centred first difference


def d2_symbol(theta):
    return 2. * (np.cos(theta) - 1.)          # second difference


def operators(theta, M):
    """Return L (full), L_fast, L_slow as 2x2 symbols for dq/dt = -L q,
    nondimensionalised by c (time unit dx/c); U = M c."""
    # full operator: characteristic speeds (M +- 1)
    sp, sm = M + 1., M - 1.
    Lw = np.diag([sp * upwind5_symbol(theta, +1), sm * upwind5_symbol(theta, -1)])
    L = T @ Lw @ T
    # fast operator: acoustic part on piecewise-constant perturbations:
    # centred c S d1 minus the Godunov dissipation c/2 d2 on each characteristic
    Lf = np.array([[0, 1], [1, 0]]) * d1_symbol(theta) - 0.5 * d2_symbol(theta) * np.eye(2)
    Ls = L - Lf
    return L, Lf, Ls


def fe_step(q, Lq_slow, Lf, h):
    """Explicit forward Euler on the full operator (control)."""
    return q - h * (Lq_slow + Lf @ q)


def fb_substeps(q, slow_tendency, Lf, h, n, beta=0.):
    """n forward-backward substeps of size h/n on dq/dt = -Lf q + slow_tendency.
    Row 2 (velocity) forward, then row 1 (pressure) backward with the updated
    velocity; beta forward-centres the pressure-gradient term (KSD2007 eq. 19
    style divergence damping)."""
    tau = h / n
    for _ in range(n):
        # velocity: forward in the pressure gradient (with optional forward centring)
        p_old, u_old = q[0], q[1]
        du = -(Lf[1, 0] * p_old + Lf[1, 1] * u_old) + slow_tendency[1]
        u_new = u_old + tau * du
        # pressure: backward in the divergence of the updated velocity
        dp = -(Lf[0, 0] * p_old + Lf[0, 1] * u_new) + slow_tendency[0]
        p_new = p_old + tau * dp
        if beta:
            # forward centring: replace p in the velocity update by p + beta*(p_new - p_old)
            u_new = u_old + tau * (-(Lf[1, 0] * (p_old + beta * (p_new - p_old)) + Lf[1, 1] * u_old) + slow_tendency[1])
            p_new = p_old + tau * (-(Lf[0, 0] * p_old + Lf[0, 1] * u_new) + slow_tendency[0])
        q = np.array([p_new, u_new])
    return q


def step_matrix(theta, M, Cdt, n, split, beta=0.):
    """Amplification matrix of one big step dt (acoustic Courant Cdt = c dt / dx)."""
    L, Lf, Ls = operators(theta, M)
    G = np.zeros((2, 2), dtype=complex)
    for col in range(2):
        q0 = np.zeros(2, dtype=complex); q0[col] = 1.
        h = 0.5 * Cdt

        def FE(q):
            slow = -(Ls @ q)
            if not split or n == 1:
                return fe_step(q, Ls @ q, Lf, h)
            return fb_substeps(q, slow, Lf, h, n, beta)
        u1 = FE(q0)
        u2 = FE(u1)
        u3 = (2. / 3.) * q0 + (1. / 3.) * FE(u2)
        u4 = FE(u3)
        G[:, col] = u4
    return G


def max_rho(M, Cdt, n, split, beta=0., nth=121):
    thetas = np.linspace(0.01, np.pi, nth)
    r = 0.
    for th in thetas:
        G = step_matrix(th, M, Cdt, n, split, beta)
        r = max(r, np.max(np.abs(np.linalg.eigvals(G))))
    return r


def max_stable_C(M, n, split, beta=0., tol=1e-9, Cmax=64., prec=0.02):
    """Largest acoustic Courant number of the big step with rho <= 1+tol:
    bracket by doubling from 0.25, then bisect to prec."""
    lo, hi = 0., 0.25
    while hi <= Cmax and max_rho(M, hi, n, split, beta) <= 1. + tol:
        lo, hi = hi, 2. * hi
    if hi > Cmax:
        return lo
    while hi - lo > prec:
        mid = 0.5 * (lo + hi)
        if max_rho(M, mid, n, split, beta) <= 1. + tol:
            lo = mid
        else:
            hi = mid
    return lo


if __name__ == "__main__":
    print("control rk3s4 + upwind5 + Godunov flux: max stable acoustic Courant (c+|U|) dt/dx")
    for M in (0., 0.14, 0.29):
        C = max_stable_C(M, 1, split=False)
        print(f"  M={M:.2f}: C_c={C:.2f}  (C_(c+U)={C*(1+M):.2f})")
    print("multirate: FB substeps per half-step; max stable big-step acoustic Courant C = c dt/dx")
    for M in (0., 0.14, 0.29):
        print(f" M={M:.2f}")
        for n in (1, 2, 3, 4, 6, 8, 12, 16):
            for beta in (0., 0.1):
                C = max_stable_C(M, n, split=True, beta=beta)
                print(f"   n={n:2d} beta={beta:.1f}: C_max={C:6.2f}  per-substep acoustic Courant={C/2/n:5.2f}  advective Courant={C*M:5.2f}")
