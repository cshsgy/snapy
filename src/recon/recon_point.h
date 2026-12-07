#pragma once

// C/C++
#include <cmath>

// base
#include <configure.h>

// snap
#include <snap/utils/sqr.h>

#include "wenoz.hpp"

// Stencil arithmetic shared by CPU and CUDA. Constants use the face dtype.

namespace snap {

// Equality takes the unclipped branch for the face-floor active-set mask.
template <typename T>
DISPATCH_MACRO inline bool below_face_floor(T value, T limit) {
  return value < limit;
}

//! Reconstruction schemes. The fifth-order WENO schemes share their coefficient
//! tables.
enum class Scheme : int { dc, plm, ppm, cp3, weno3, cp5, weno5, wenoz };

//! stencil width and coefficient count of each scheme. ncoeff is the uniform
//! table; ncoeff_nu is one face's row of a per-face x1 table (0: the scheme
//! has none). A weno5 row, uniform or per-face, holds its three linear weights
//! d after the nine stencil rows (45 + 3).
template <Scheme S>
struct SchemeTraits {
  static constexpr bool weno5_table = S == Scheme::weno5 || S == Scheme::wenoz;
  static constexpr int stencil =
      S == Scheme::dc                                              ? 1
      : S == Scheme::plm || S == Scheme::cp3 || S == Scheme::weno3 ? 3
                                                                   : 5;
  static constexpr int ncoeff = S == Scheme::cp3     ? 3
                                : S == Scheme::weno3 ? 12
                                : S == Scheme::cp5   ? 5
                                : weno5_table        ? 48
                                                     : 0;
  static constexpr int ncoeff_nu = S == Scheme::cp5 ? 5 : weno5_table ? 48 : 0;
};

constexpr int kWeno5NuCoeff = SchemeTraits<Scheme::weno5>::ncoeff_nu;
constexpr int kPoly5NuCoeff = SchemeTraits<Scheme::cp5>::ncoeff_nu;

// Shared coefficient definition for module buffers and the WENO-Z formula.
struct UniformWeno5 {
  double rows[9][5] = {{-1. / 6., 5. / 6., 1. / 3., 0., 0.},
                       {0., 1. / 3., 5. / 6., -1. / 6., 0.},
                       {0., 0., 11. / 6., -7. / 6., 1. / 3.},
                       {1., -2., 1., 0., 0.},
                       {1., -4., 3., 0., 0.},
                       {0., 1., -2., 1., 0.},
                       {0., -1., 0., 1., 0.},
                       {0., 0., 1., -2., 1.},
                       {0., 0., 3., -4., 1.}};
  double weights[3] = {.3, .6, .1};
  DISPATCH_MACRO constexpr double operator()(int i, bool plus) const {
    if (i >= 45) return weights[i - 45];
    return rows[i / 5][plus ? 4 - i % 5 : i % 5];
  }
};
inline constexpr UniformWeno5 kUniformWeno5{};

template <int N, typename T>
DISPATCH_MACRO inline T _vvdot(T const* v1, T const* v2) {
  T out = T(0);
  for (int i = 0; i < N; ++i) {
    out += v1[i] * v2[i];
  }
  return out;
}

//! polynomial: sum_k c[k] * src[k]
template <typename T, int N>
DISPATCH_MACRO inline T poly_point(T const* src, int stride, T const* c) {
  T out = T(0);
  for (int k = 0; k < N; ++k) {
    out += c[k] * src[k * stride];
  }
  return out;
}

//! the WENO weight epsilon
template <typename T>
DISPATCH_MACRO constexpr T weno_eps() {
  return T(1e-6);
}

//! WENO's scale-invariant prologue: vscale = mean |src| over the N points
//! (1 without scale), and phi = src / vscale unless vscale is 0
template <int N, typename T>
DISPATCH_MACRO inline T weno_scale(T const* src, int stride, bool scale,
                                   T* phi) {
  if (!scale) {
    for (int k = 0; k < N; ++k) phi[k] = src[k * stride];
    return T(1);
  }
  T sum = std::fabs(src[0]);
  for (int k = 1; k < N; ++k) sum += std::fabs(src[k * stride]);
  T vscale = sum / T(N);
  if (vscale != T(0))
    for (int k = 0; k < N; ++k) phi[k] = src[k * stride] / vscale;
  return vscale;
}

//! WENO3: c = two candidate rows, then two smoothness rows (3 each)
template <typename T>
DISPATCH_MACRO inline T weno3_weighted(T const* phi, T vscale, T const* c) {
  T const* c1 = c;
  T const* c2 = c1 + 3;
  T const* c3 = c2 + 3;
  T const* c4 = c3 + 3;

  T p0 = _vvdot<3>(phi, c1);
  T p1 = _vvdot<3>(phi, c2);

  T beta0 = SNAP_SQR(_vvdot<3>(phi, c3));
  T beta1 = SNAP_SQR(_vvdot<3>(phi, c4));

  T alpha0 = T(2.0 / 3.0) / SNAP_SQR(beta0 + weno_eps<T>());
  T alpha1 = T(1.0 / 3.0) / SNAP_SQR(beta1 + weno_eps<T>());

  return (alpha0 * p0 + alpha1 * p1) / (alpha0 + alpha1) * vscale;
}

//! WENO5: c = three candidate rows, six smoothness rows (5 each), then the
//! three linear weights d. c is one face's row of a per-face x1 table or the
//! uniform table, whose d is .3, .6, .1 (V3 C9: both read d, so the weights
//! are in the table's dtype)
template <typename T>
struct Weno5Weights {
  T a0, a1, a2;
};

template <typename T, bool Z = false>
DISPATCH_MACRO inline Weno5Weights<T> weno5_weights(T const* phi, T const* c) {
  T const* c4 = c + 15;
  T const* c5 = c4 + 5;
  T const* c6 = c5 + 5;
  T const* c7 = c6 + 5;
  T const* c8 = c7 + 5;
  T const* c9 = c8 + 5;
  Weno5Weights<T> w;
  T s0 = _vvdot<5>(phi, c4), f0 = _vvdot<5>(phi, c5);
  T s1 = _vvdot<5>(phi, c6), f1 = _vvdot<5>(phi, c7);
  T s2 = _vvdot<5>(phi, c8), f2 = _vvdot<5>(phi, c9);
  T const* d = c9 + 5;
  if constexpr (Z) {
    T z0, z1, z2;
    wenoz_smoothness(s0, f0, s1, f1, s2, f2, z0, z1, z2);
    w.a0 = d[0] * z0;
    w.a1 = d[1] * z1;
    w.a2 = d[2] * z2;
  } else {
    T beta0 = T(13. / 12.) * SNAP_SQR(s0) + T(.25) * SNAP_SQR(f0);
    T beta1 = T(13. / 12.) * SNAP_SQR(s1) + T(.25) * SNAP_SQR(f1);
    T beta2 = T(13. / 12.) * SNAP_SQR(s2) + T(.25) * SNAP_SQR(f2);
    w.a0 = d[0] / SNAP_SQR(beta0 + weno_eps<T>());
    w.a1 = d[1] / SNAP_SQR(beta1 + weno_eps<T>());
    w.a2 = d[2] / SNAP_SQR(beta2 + weno_eps<T>());
  }

  return w;
}

template <typename T, bool Z = false>
DISPATCH_MACRO inline T weno5_weighted(T const* phi, T vscale, T const* c) {
  T p0 = _vvdot<5>(phi, c);
  T p1 = _vvdot<5>(phi, c + 5);
  T p2 = _vvdot<5>(phi, c + 10);
  auto [a0, a1, a2] = weno5_weights<T, Z>(phi, c);
  return vscale * (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2);
}

// The owning thread replicates its boundary face directly from the register.
template <int Stencil, typename T>
DISPATCH_MACRO inline void store_face(T* out, int stride, int start, int nline,
                                      int face_offset, T value) {
  constexpr int first = Stencil / 2 + 1;
  int last = nline - first, face = start + face_offset;
  if (face < first || face > last) return;
  out[face * stride] = value;
  if (face == first)
    for (int i = 0; i < first; ++i) out[i * stride] = value;
  if (face == last)
    for (int i = last + 1; i < nline; ++i) out[i * stride] = value;
}

}  // namespace snap
