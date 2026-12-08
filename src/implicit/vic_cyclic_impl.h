#pragma once

// eigen
#include <Eigen/Dense>

// base
#include <configure.h>

// snap
#include <snap/math/lubksb.h>
#include <snap/math/ludcmp.h>
#include <snap/snap.h>

#include "implicit_dispatch.hpp"
#include "vic_solve_failure.h"

namespace snap {

// The cyclic (periodic) block-tridiagonal solve of one VIC line held in one
// block (V3 horizontal implicit, task c2):
//
//   a_i x_i + b_i x_{i-1} + c_i x_{i+1} = r_i,  i = 0 .. n-1,
//   x_{-1} = x_{n-1}, x_n = x_0.
//
// The corner blocks b_0 (row 0, column n-1) and c_{n-1} (row n-1, column 0)
// are a rank-N update of a block-tridiagonal T (Numerical Recipes' cyclic
// gamma trick, by blocks): with G = -a_0,
//   A = T + U V^T,  U = [G; 0; ...; 0; c_{n-1}],  V^T = [I, 0, ..., G^{-1} b_0]
//   T = A with a_0 -> a_0 - G = 2 a_0 and
//              a_{n-1} -> a_{n-1} - c_{n-1} G^{-1} b_0, no corners.
// One block-Thomas factorisation of T solves y (T y = r) and the N columns of
// Z (T Z = U) together; then x = y - Z (I + V^T Z)^{-1} V^T y (block
// Woodbury, an N x N system). Rank N = the block size: 3 for the partial
// matrix, 5 for the full one.
//
// Storage, as ForwardSweep's: a[i] <- T's a'^{-1} c_i, delta[i] <- y_i then
// x_i; b[i] (read once, at row i) <- the Z_i block. rhs is built from du as
// in ForwardSweep (partial matrix: minus the assembly's m_t term in delta).
// Returns false (delta set to NaN) on a singular block.
template <typename T, int N>
VIC_FORCEINLINE bool DISPATCH_MACRO vic_cyclic_sweep(
    Eigen::Matrix<T, N, N>* a, Eigen::Matrix<T, N, N>* b,
    Eigen::Matrix<T, N, N>* c, Eigen::Matrix<T, N, 1>* delta, T* du, double dt,
    int n, int dir, int ny, int stride1, int stride2) {
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  using Rows = Eigen::Matrix<T, N, N, Eigen::RowMajor>;
  using Rhs = Eigen::Matrix<T, N, 2 * N + 1, Eigen::RowMajor>;
  int indx[N];

  auto fail = [&]() { return vic_fail_column(delta, 0, n - 1); };
  auto finite = [&](Rhs const& m) {
    for (int r = 0; r < N; ++r)
      for (int s = 0; s < 2 * N + 1; ++s)
        if (!std::isfinite(m(r, s))) return false;
    return true;
  };

  // the corners and G, kept before a, b, c are overwritten
  Matrix const G = -a[0];
  Matrix const b0 = b[0];
  Matrix const cn = c[n - 1];
  // G^{-1} b_0
  Matrix Gb;
  {
    Rows lu = G;
    if (ludcmp(lu, indx) == 0) return fail();
    Eigen::Matrix<T, N, N, Eigen::RowMajor> x = b0;
    lubksb(lu, indx, x);
    Gb = x;
  }

  // forward elimination of T with the columns [c_i | r_i | U_i]
  Rhs prev;  // [C_{i-1} | y'_{i-1} | Z'_{i-1}]
  for (int i = 0; i < n; ++i) {
    Vector rhs;
    T const* d = du + i * stride2;
    rhs(0) = d[IDN * stride1];
    for (int s = 0; s < ny; ++s) rhs(0) += d[(ICY + s) * stride1];
    rhs(0) /= dt;
    rhs(1) = d[(IVX + dir) * stride1] / dt;
    if constexpr (N == 3) {
      rhs(2) = d[IPR * stride1] / dt;
      for (int row = 0; row < N; ++row)
        if (delta[i](row) != 0) rhs(row) -= delta[i](row);
    } else {
      rhs(2) = d[(IVX + (IVY - IVX + dir) % 3) * stride1] / dt;
      rhs(3) = d[(IVX + (IVZ - IVX + dir) % 3) * stride1] / dt;
      rhs(4) = d[IPR * stride1] / dt;
    }

    Matrix ai = a[i];
    if (i == 0) ai -= G;
    if (i == n - 1) ai -= cn * Gb;

    Rhs m;
    if (i < n - 1)
      m.template leftCols<N>() = c[i];
    else
      m.template leftCols<N>().setZero();  // T has no corner
    m.col(N) = rhs;
    m.template rightCols<N>().setZero();
    if (i == 0) m.template rightCols<N>() += G;
    if (i == n - 1) m.template rightCols<N>() += cn;
    if (i > 0) {
      Matrix const bi = b[i];
      ai -= bi * prev.template leftCols<N>();
      m.template rightCols<N + 1>() -= bi * prev.template rightCols<N + 1>();
    }
    Rows lu = ai;
    if (ludcmp(lu, indx) == 0) return fail();
    lubksb(lu, indx, m);
    if (!finite(m)) return fail();
    a[i] = m.template leftCols<N>();
    delta[i] = m.col(N);
    b[i] = m.template rightCols<N>();
    prev = m;
  }

  // back substitution of T: y_i -= C_i y_{i+1}, Z_i -= C_i Z_{i+1}
  for (int i = n - 2; i >= 0; --i) {
    Matrix const ci = a[i];
    delta[i] -= ci * delta[i + 1];
    b[i] -= ci * b[i + 1];
  }

  // block Woodbury: (I + V^T Z) alpha = V^T y, x = y - Z alpha
  Vector vy = delta[0] + Gb * delta[n - 1];
  Rows cap = Matrix::Identity() + b[0] + Gb * b[n - 1];
  if (ludcmp(cap, indx) == 0) return fail();
  lubksb(cap, indx, vy);
  for (int i = 0; i < n; ++i) {
    delta[i] -= b[i] * vy;
    for (int row = 0; row < N; ++row)
      if (!std::isfinite(delta[i](row))) return fail();
  }
  return true;
}

}  // namespace snap
