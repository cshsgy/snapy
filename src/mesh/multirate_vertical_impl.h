#pragma once

// base
#include <configure.h>

// snap
#include <snap/snap.h>

#include "multirate_vertical.hpp"

namespace snap {

//! one column of the vertical fast update (multirate_vertical.hpp)
DISPATCH_MACRO inline void fast_vertical_column(FastVerticalArgs const& a,
                                                int col) {
  int k = col / a.nc2, j = col % a.nc2;
  int n = a.ni, nf = n + 1;
  int64_t fs0 = (int64_t)a.nc3 * a.nc2 * nf;
  double* fl = a.flux + (int64_t)col * nf;
  if (a.corner_skip >= 0) {
    // the corner null test: a column inside one of the four corner squares
    // (the halo's corner block plus corner_skip interior cells each way)
    // keeps its e and posts no flux
    int w = a.ng + a.corner_skip;
    bool cj = j < w || j >= a.nc2 - w, ck = k < w || k >= a.nc3 - w;
    if (cj && ck) {
      for (int f = 0; f < nf; ++f)
        fl[f] = fl[fs0 + f] = fl[2 * fs0 + f] = 0.;
      return;
    }
  }
  double* e = a.e + k * a.es1 + j * a.es2;
  double const* g = a.gm1 + (int64_t)col * n;
  double const* cf = a.cf + (int64_t)col * nf;
  double const* hf = a.hf + (int64_t)col * nf;
  double const* A = a.area + (int64_t)col * nf;
  double const* V = a.vol + (int64_t)col * n;
  double* sc = a.scratch + (int64_t)col * n * 6;
  double tau = a.tau_device ? *a.tau_device : a.tau;
  double grav = a.grav;
  auto m = [&](int i) -> double& { return e[(int64_t)IVX * a.es0 + i]; };
  auto E = [&](int i) -> double& { return e[(int64_t)IPR * a.es0 + i]; };
  auto R = [&](int i) -> double& { return e[(int64_t)IDN * a.es0 + i]; };

  // block Thomas: rows (m1, E'), blocks B (cell i-1), D (cell i), C (i+1)
  double Ap[4] = {0., 0., 0., 0.}, dp[2] = {0., 0.};
  for (int i = 0; i < n; ++i) {
    double al = tau / V[i];
    double Au = A[i + 1], Al = A[i], cu = cf[i + 1], cl = cf[i];
    double hu = hf[i + 1], hl = hf[i], gi = g[i];
    double B[4] = {0., 0., 0., 0.}, C[4] = {0., 0., 0., 0.};
    double D[4] = {1., 0., 0., 1.};
    if (i < n - 1) {
      double gu = g[i + 1];
      D[0] += al * Au * 0.5 * cu;
      D[1] += al * Au * 0.5 * gi;
      C[0] += -al * Au * 0.5 * cu;
      C[1] += al * Au * 0.5 * gu;
      D[2] += al * Au * hu * 0.5;
      D[3] += al * Au * hu * gi / (2. * cu);
      C[2] += al * Au * hu * 0.5;
      C[3] += -al * Au * hu * gu / (2. * cu);
    } else {  // top wall: p'* = p' + c m1 of the cell, m* = 0 (an open top
              // was tried, ADI thread 1797061234: it leaks mass and did not
              // cure the tall column, so the lid stays)
      D[0] += al * Au * cu;
      D[1] += al * Au * gi;
    }
    if (i > 0) {
      double gl = g[i - 1];
      D[0] += al * Al * 0.5 * cl;
      D[1] += -al * Al * 0.5 * gi;
      B[0] += -al * Al * 0.5 * cl;
      B[1] += -al * Al * 0.5 * gl;
      D[2] += -al * Al * hl * 0.5;
      D[3] += al * Al * hl * gi / (2. * cl);
      B[2] += -al * Al * hl * 0.5;
      B[3] += -al * Al * hl * gl / (2. * cl);
    } else {  // bottom wall: p'* = p' - c m1 of the cell, m* = 0
      D[0] += al * Al * cl;
      D[1] += -al * Al * gi;
    }
    // the buoyancy of the solved density, tau g rho'*, rho'* = rho' - tau
    // [A m*]_lo^hi / V: implicit, as the pressure terms (explicit it is the
    // gravity-wave Courant number N tau that bounds the substep, and the
    // stage substeps of a rho 3 arm sit far above it); the explicit part
    // tau g rho' stays on the right-hand side
    double bg = tau * grav * al;
    if (i < n - 1) {
      double gu = g[i + 1];
      D[0] += bg * Au * 0.5;
      C[0] += bg * Au * 0.5;
      D[1] += bg * Au * gi / (2. * cu);
      C[1] += -bg * Au * gu / (2. * cu);
    }
    if (i > 0) {
      double gl = g[i - 1];
      D[0] += -bg * Al * 0.5;
      B[0] += -bg * Al * 0.5;
      D[1] += bg * Al * gi / (2. * cl);
      B[1] += -bg * Al * gl / (2. * cl);
    }
    // the x1 metric source of the cell pressure and the gravity work
    D[1] += -al * gi * (Au - Al);
    D[2] += -tau * grav;
    double r0 = m(i) + tau * grav * R(i);
    double r1 = E(i);
    if (i > 0) {
      // D -= B Ap; r -= B dp
      D[0] -= B[0] * Ap[0] + B[1] * Ap[2];
      D[1] -= B[0] * Ap[1] + B[1] * Ap[3];
      D[2] -= B[2] * Ap[0] + B[3] * Ap[2];
      D[3] -= B[2] * Ap[1] + B[3] * Ap[3];
      r0 -= B[0] * dp[0] + B[1] * dp[1];
      r1 -= B[2] * dp[0] + B[3] * dp[1];
    }
    double det = D[0] * D[3] - D[1] * D[2];
    double I[4] = {D[3] / det, -D[1] / det, -D[2] / det, D[0] / det};
    // Ap = I C; dp = I r
    Ap[0] = I[0] * C[0] + I[1] * C[2];
    Ap[1] = I[0] * C[1] + I[1] * C[3];
    Ap[2] = I[2] * C[0] + I[3] * C[2];
    Ap[3] = I[2] * C[1] + I[3] * C[3];
    dp[0] = I[0] * r0 + I[1] * r1;
    dp[1] = I[2] * r0 + I[3] * r1;
    double* s = sc + i * 6;
    s[0] = Ap[0], s[1] = Ap[1], s[2] = Ap[2], s[3] = Ap[3];
    s[4] = dp[0], s[5] = dp[1];
  }
  // back substitution into the rows
  double xn0 = 0., xn1 = 0.;
  for (int i = n - 1; i >= 0; --i) {
    double const* s = sc + i * 6;
    double x0 = s[4], x1 = s[5];
    if (i < n - 1) {
      x0 -= s[0] * xn0 + s[1] * xn1;
      x1 -= s[2] * xn0 + s[3] * xn1;
    }
    m(i) = x0;
    E(i) = x1;
    xn0 = x0, xn1 = x1;
  }
  // the face fluxes of the solved state and the density row
  for (int f = 0; f <= n; ++f) {
    double mf, pf;
    if (f == 0) {
      mf = 0.;
      pf = g[0] * E(0) - cf[0] * m(0);
    } else if (f == n) {
      mf = 0.;
      pf = g[n - 1] * E(n - 1) + cf[n] * m(n - 1);
    } else {
      double pL = g[f - 1] * E(f - 1), pR = g[f] * E(f);
      mf = 0.5 * (m(f - 1) + m(f)) + (pL - pR) / (2. * cf[f]);
      pf = 0.5 * (pL + pR) + 0.5 * cf[f] * (m(f - 1) - m(f));
    }
    fl[f] = mf;
    fl[fs0 + f] = pf;
    fl[2 * fs0 + f] = hf[f] * mf;
  }
  for (int i = 0; i < n; ++i)
    R(i) -= tau * (A[i + 1] * fl[i + 1] - A[i] * fl[i]) / V[i];
}

}  // namespace snap
