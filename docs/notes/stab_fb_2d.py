"""2D forward-backward substep limit for the fast acoustic operator with the HLLC
jump dissipation in each direction (the substep of draft r2 section 3.2), on a
square grid, dx = dy = 1, time unit dx/c. State (p/(rho0 c), u, v); per
substep: u, v forward in the pressure gradient (with their own dissipation),
p backward in the divergence of the updated velocities (with its dissipation).
Pure substep stability (no slow forcing), worst case over all (theta_x, theta_y).
Reports the max stable c tau/dx, to compare with the 1D value 0.83 and the
sqrt(2) assumption of r2 (0.587). Usage: python -I stab_fb_2d.py"""
import numpy as np

def substep_matrix(tx, ty, tau, dissipation=True):
    d1x, d1y = 1j * np.sin(tx), 1j * np.sin(ty)
    d2x, d2y = 2. * (np.cos(tx) - 1.), 2. * (np.cos(ty) - 1.)
    kx = -0.5 * d2x if dissipation else 0.   # dissipation symbols (>= 0)
    ky = -0.5 * d2y if dissipation else 0.
    # forward: u' = u - tau (d1x p + kx u);  v' = v - tau (d1y p + ky v)
    # backward: p' = p - tau (d1x u' + d1y v' + (kx + ky) p)
    # (the mass-row dissipation acts on p through both directions)
    M = np.zeros((3, 3), dtype=complex)
    # rows: p, u, v ; columns: p, u, v
    Fu = np.array([-tau * d1x, 1 - tau * kx, 0.])
    Fv = np.array([-tau * d1y, 0., 1 - tau * ky])
    Fp = np.array([1 - tau * (kx + ky), 0., 0.]) - tau * d1x * Fu - tau * d1y * Fv
    M[0] = Fp; M[1] = Fu; M[2] = Fv
    return M

def max_rho(tau, nth=61, dissipation=True):
    r = 0.
    for tx in np.linspace(0., np.pi, nth):
        for ty in np.linspace(0., np.pi, nth):
            if tx == 0. and ty == 0.: continue
            r = max(r, np.max(np.abs(np.linalg.eigvals(substep_matrix(tx, ty, tau, dissipation)))))
    return r

def limit(dissipation=True, tol=1e-9):
    lo, hi = 0., 0.1
    while max_rho(hi, dissipation=dissipation) <= 1 + tol:
        lo, hi = hi, hi + 0.1
    while hi - lo > 0.005:
        mid = 0.5 * (lo + hi)
        if max_rho(mid, dissipation=dissipation) <= 1 + tol: lo = mid
        else: hi = mid
    return lo

if __name__ == "__main__":
    for dis in (True, False):
        print(f"2D FB substep, HLLC dissipation {'on' if dis else 'off'}: max stable c tau/dx = {limit(dis):.3f}", flush=True)
    # 1D check with the same code (ty = 0 plane waves only)
    def max_rho_1d(tau):
        return max(np.max(np.abs(np.linalg.eigvals(substep_matrix(tx, 0., tau)))) for tx in np.linspace(0.01, np.pi, 121))
    lo, hi = 0., 0.1
    while max_rho_1d(hi) <= 1 + 1e-9: lo, hi = hi, hi + 0.1
    while hi - lo > 0.005:
        mid = 0.5 * (lo + hi)
        if max_rho_1d(mid) <= 1 + 1e-9: lo = mid
        else: hi = mid
    print(f"1D FB substep (ty = 0) with dissipation: max stable c tau/dx = {lo:.3f}", flush=True)
    for C_run in (4.78,):
        for c2 in (0.587, 0.50):
            print(f"ice giant C_run {C_run}: n_2D = ceil({C_run}/(0.81*{c2})) = {int(np.ceil(C_run/(0.81*c2)))}")
