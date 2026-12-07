"""Linear stability and accuracy of the WS2002-style RESTART form of a multirate
rk3s4 (SSPRK(4,3)) for the 1D linearised acoustic-advection system (dx = 1,
time unit dx/c, U = M c), same operators as stab_multirate.py:
  L (control) = upwind5 on each characteristic (U +- c), Godunov flux;
  L_fast = centred acoustic + HLLC jump dissipation (piecewise-constant states);
  L_slow = L - L_fast.
rk3s4 in Butcher form: c = (0, 1/2, 1, 1/2), A = [[0],[1/2,0],[1/2,1/2,0],
[1/6,1/6,1/6,0]], b = (1/6,1/6,1/6,1/2). Restart form (Knoth-Wolke / WS2002 /
MIS with constant forcing): stage i integrates from u0 over c_i dt
    v' = -L_fast v + F_i,   F_i = sum_j (a_ij / c_i) (-L_slow Y_j),
and the output integrates from u0 over dt with F = sum_j b_j (-L_slow Y_j).
Fast integration: 'exact' (matrix exponential, infinitesimal method) or n
forward-backward substeps (momentum forward in the pressure gradient, pressure
backward in the updated divergence) of length c_i dt / n_i with n_i = ceil(n c_i)
substeps per stage (n per unit dt).
Outputs: stability limit C_max(n, M); 48 dx mode amplitude after one period for
the control and for the multirate forms at given C (criterion iii).
Usage: python -I stab_restart.py
"""
import numpy as np
from scipy.linalg import expm

SQ = np.sqrt(2.)
T = np.array([[1, 1], [1, -1]]) / SQ
C_RK = np.array([0., .5, 1., .5])
A_RK = np.array([[0, 0, 0, 0], [.5, 0, 0, 0], [.5, .5, 0, 0], [1 / 6, 1 / 6, 1 / 6, 0]])
B_RK = np.array([1 / 6, 1 / 6, 1 / 6, .5])


def upwind5_symbol(theta, direction):
    c = np.array([-2, 15, -60, 20, 30, -3]) / 60.
    off = np.array([-3, -2, -1, 0, 1, 2])
    if direction < 0:
        c = -c[::-1]
        off = -off[::-1]
    return np.sum(c * np.exp(1j * off * theta))


def operators(theta, M):
    sp, sm = M + 1., M - 1.
    Lw = np.diag([sp * upwind5_symbol(theta, +1), sm * upwind5_symbol(theta, -1)])
    L = T @ Lw @ T
    Lf = np.array([[0, 1], [1, 0]]) * (1j * np.sin(theta)) - 0.5 * (2. * (np.cos(theta) - 1.)) * np.eye(2)
    return L, Lf, L - Lf


def fast_exact(v0, F, Lf, h):
    """exact solution of v' = -Lf v + F over h (F constant)."""
    if h == 0.:
        return v0
    E = expm(-Lf * h)
    # integral_0^h exp(-Lf (h-s)) F ds = Lf^{-1} (I - E) F  (Lf invertible for theta>0)
    return E @ v0 + np.linalg.solve(Lf, (np.eye(2) - E) @ F)


def fast_fb(v, F, Lf, h, n, beta=0.):
    """n forward-backward substeps of v' = -Lf v + F over h. Momentum forward in
    the pressure gradient, pressure backward in the updated divergence. beta is
    KSD2007 eq. 19: the pressure in the gradient term is p* = p^tau + beta
    (p^tau - p^(tau-dtau)), the previous substep's backward difference."""
    if h == 0.:
        return v
    tau = h / n
    p_prev = v[0]
    for _ in range(n):
        p_old, u_old = v[0], v[1]
        p_star = p_old + beta * (p_old - p_prev)
        u_new = u_old + tau * (-(Lf[1, 0] * p_star + Lf[1, 1] * u_old) + F[1])
        p_new = p_old + tau * (-(Lf[0, 0] * p_old + Lf[0, 1] * u_new) + F[0])
        p_prev = p_old
        v = np.array([p_new, u_new])
    return v


def fast_fe1(v0, F, Lf, h):
    """the n = 1 forward step of the restart form: v = u0 + h (F - Lf u0)."""
    return v0 + h * (F - Lf @ v0)


def step_restart(theta, M, Cdt, mode, n=1, beta=0.):
    """2x2 amplification over one big step dt (acoustic Courant Cdt = c dt/dx).
    mode: 'control' (plain rk3s4 on L), 'exact' (fast integrated exactly),
    'fb' (n forward-backward substeps per unit dt, n_i = ceil(n c_i) per stage)."""
    L, Lf, Ls = operators(theta, M)
    G = np.zeros((2, 2), dtype=complex)
    for col in range(2):
        u0 = np.zeros(2, dtype=complex); u0[col] = 1.
        Y = [u0]
        if mode == 'control':
            for i in range(1, 4):
                Y.append(u0 + Cdt * sum(A_RK[i, j] * (-(L @ Y[j])) for j in range(i)))
            out = u0 + Cdt * sum(B_RK[j] * (-(L @ Y[j])) for j in range(4))
        else:
            def integrate(h, F):
                if mode == 'exact':
                    return fast_exact(u0, F, Lf, h)
                if mode == 'fe1':
                    return fast_fe1(u0, F, Lf, h)
                ni = max(1, int(np.ceil(n * h / Cdt)))
                return fast_fb(u0, F, Lf, h, ni, beta)
            for i in range(1, 4):
                h = C_RK[i] * Cdt
                F = sum((A_RK[i, j] / C_RK[i]) * (-(Ls @ Y[j])) for j in range(i))
                Y.append(integrate(h, F))
            F = sum(B_RK[j] * (-(Ls @ Y[j])) for j in range(4))
            out = integrate(Cdt, F)
        G[:, col] = out
    return G


def max_rho(M, Cdt, mode, n=1, beta=0., nth=121):
    r = 0.
    for th in np.linspace(0.01, np.pi, nth):
        G = step_restart(th, M, Cdt, mode, n, beta)
        r = max(r, np.max(np.abs(np.linalg.eigvals(G))))
    return r


def max_stable_C(M, mode, n=1, beta=0., tol=1e-9, Cmax=64., prec=0.02):
    lo, hi = 0., 0.25
    while hi <= Cmax and max_rho(M, hi, mode, n, beta) <= 1. + tol:
        lo, hi = hi, 2. * hi
    if hi > Cmax:
        return lo
    while hi - lo > prec:
        mid = 0.5 * (lo + hi)
        if max_rho(M, mid, mode, n, beta) <= 1. + tol:
            lo = mid
        else:
            hi = mid
    return lo


def mode_amplitude_one_period(M, Cdt, mode, n=1, beta=0., wavelength=48.):
    """amplitude of the right-moving acoustic eigenmode of wavelength (in dx)
    after one period (wavelength / (1+M) time units, i.e. wavelength/((1+M) Cdt) steps,
    rounded to the nearest whole number of steps) relative to the exact solution."""
    theta = 2 * np.pi / wavelength
    steps = max(1, int(round(wavelength / ((1. + M) * Cdt))))
    G = step_restart(theta, M, Cdt, mode, n, beta)
    Gn = np.linalg.matrix_power(G, steps)
    # right-moving characteristic w+ = (q1+q2)/sqrt2
    wplus = np.array([1., 1.]) / SQ
    out = Gn @ wplus
    return np.abs(out @ wplus.conj()), steps


def margin_table(T_stage=0.2202, T_once=0.0016, T_sub=0.0048, margin=1.4 / 1.73, c_sub=0.83):
    """GO numbers: n per unit dt from the restart-form limit at the control's
    margin; S = 4 rho T_stage / (4 T_stage + 4 T_once + 3 n T_sub) (rk3s4 has four
    slow RHS and four fast integrations of total length 3 dt per step)."""
    print("margin-matched operating points (C_run <= margin * c_sub * n):")
    print(f"  T_stage={T_stage} T_once={T_once} T_sub={T_sub} margin={margin:.3f} c_sub={c_sub}")
    cases = [("ice giant", 0.29, 4.4), ("channel slow wind", 0.31, 4.2), ("channel fast wind", 0.14, 8.3),
             ("jupiter_gcm rho 6", 0.0, 6.0), ("jupiter_gcm rho 12", 0.0, 12.0)]
    for name, M, rho in cases:
        C0 = 1.4 / (1 + M)
        C_run = rho * C0
        n = int(np.ceil(C_run / (margin * c_sub)))
        S = 4 * rho * T_stage / (4 * T_stage + 4 * T_once + 3 * n * T_sub)
        a_ctrl, _ = mode_amplitude_one_period(M, C0, 'control')
        a_ex, _ = mode_amplitude_one_period(M, C_run, 'exact')
        a_fb, _ = mode_amplitude_one_period(M, C_run, 'fb', n)
        print(f"  {name:18s} M={M:.2f} rho={rho:4.1f} C0={C0:.3f} C_run={C_run:5.2f} n={n:2d} substeps/step={3*n:3d} "
              f"S={S:.2f}  48dx amplitude: control {a_ctrl:.4f} exact {a_ex:.4f} fb {a_fb:.4f} ratio fb/control {a_fb/a_ctrl:.4f}", flush=True)
        # S >= 2 needs rho >= ...
    return


if __name__ == "__main__":
    print("control rk3s4 (Butcher form, same as stab_multirate): max stable c dt/dx")
    ctrl = {}
    for M in (0., 0.14, 0.29):
        ctrl[M] = max_stable_C(M, 'control')
        print(f"  M={M:.2f}: C_c={ctrl[M]:.2f}  (C_(c+U)={ctrl[M]*(1+M):.2f})", flush=True)
    print("restart form, exact fast integration (infinitesimal): max stable C")
    for M in (0., 0.14, 0.29):
        C = max_stable_C(M, 'exact')
        print(f"  M={M:.2f}: C_max={C:.2f}  advective M*C={C*M:.2f}", flush=True)
    print("restart form, FB substeps (n per unit dt; n_i = ceil(n c_i) per stage): max stable C, per-substep Courant C/n")
    for M in (0., 0.14, 0.29):
        print(f" M={M:.2f}")
        for n in (1, 2, 3, 4, 6, 8, 12, 16):
            C = max_stable_C(M, 'fb', n)
            print(f"   n={n:2d}: C_max={C:6.2f}  per-substep={C/n:5.2f}  advective={C*M:5.2f}", flush=True)
    print("criterion (iii): 48 dx right-moving acoustic mode, amplitude after one period")
    for M in (0., 0.29):
        Cc = 1.4 / (1 + M)  # control at production CFL 1.4 on (c+U)
        a, st = mode_amplitude_one_period(M, Cc, 'control')
        print(f" M={M:.2f} control C={Cc:.3f}: amplitude={a:.4f} over {st} steps", flush=True)
        for C in (3., 4., 6., 8.4, 12., 16.8):
            ae, ste = mode_amplitude_one_period(M, C, 'exact')
            line = f"   C={C:5.2f}: exact-fast {ae:.4f} ({ste} steps)"
            for n in (4, 8, 16):
                af, _ = mode_amplitude_one_period(M, C, 'fb', n)
                line += f"  fb n={n}: {af:.4f}"
            print(line, flush=True)
    print("restart form, n = 1 forward step (criterion i-b): stability and the O(dt^2) splitting term")
    for M in (0., 0.14, 0.29):
        C = max_stable_C(M, 'fe1')
        C0 = 1.4 / (1 + M)
        th = 2 * np.pi / 48.
        diffs = []
        for Cc in (C0, C0 / 2, C0 / 4):
            Gc = step_restart(th, M, Cc, 'control'); Gf = step_restart(th, M, Cc, 'fe1')
            diffs.append(np.max(np.abs(Gf - Gc)))
        print(f"  M={M:.2f}: C_max(fe1)={C:.2f}; |G_fe1 - G_control| at 48dx for C0, C0/2, C0/4 = "
              f"{diffs[0]:.3e}, {diffs[1]:.3e}, {diffs[2]:.3e} (ratios {diffs[0]/diffs[1]:.2f}, {diffs[1]/diffs[2]:.2f})", flush=True)
    print("restart form, FB with KSD eq. 19 beta=0.1: max stable C (M=0, 0.29)")
    for M in (0., 0.29):
        for n in (4, 8):
            print(f"  M={M:.2f} n={n}: C_max={max_stable_C(M, 'fb', n, 0.1):.2f}", flush=True)
    margin_table()
