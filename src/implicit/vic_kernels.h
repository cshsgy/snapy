#pragma once

// eigen
#include <Eigen/Dense>

// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>

// base
#include <configure.h>

// snap
#include "forward_sweep_impl.h"
#include "implicit_dispatch.hpp"
#include "vic_assemble_impl.h"
#include "vic_cyclic_impl.h"
#include "vic_redistribute_impl.h"

namespace snap {

//! The operands of the VIC TensorIterator (ImplicitHydroImpl::vic_config);
//! the Woodbury solve adds z0, z1 and the wall coefficients. kVicStatus is
//! the column's VicStatusBit (V3 I-5), one value per column (the operand is
//! broadcast along the rows and layers), in the solve's dtype.
enum VicOperand : int {
  kVicDu = 0,
  kVicMassFix,
  kVicW,
  kVicGamma,
  kVicArea,
  kVicVol,
  kVicA,
  kVicB,
  kVicC,
  kVicDelta,
  kVicWorkLo,
  kVicWorkHi,
  kVicStatus,
  kVicZ0,
  kVicZ1,
  kVicKt0,  //!< the wall slopes' third points, one value per column
  kVicKt1
};

//! a column's layout, the same for every column of the iterator
struct VicLayout {
  int nlayer, ny, stride1, stride2;
};

template <typename T>
DISPATCH_MACRO T* vic_op(char* const* p, int k) {
  return reinterpret_cast<T*>(p[k]);
}

//! the predicated FP64 stage (I-6): a column it does not solve
template <typename T>
DISPATCH_MACRO bool vic_skipped(char* const* p) {
  return static_cast<int32_t>(vic_op<T>(p, kVicStatus)[0]) & kVicSkipColumn;
}

//! assemble a[i], b[i], c[i] of cell i
template <typename T, int N>
DISPATCH_MACRO void vic_assemble_cell(char* const* p, VicLayout const& L, int i,
                                      double dt, double grav, int dir,
                                      bool periodic = false) {
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto delta = vic_op<Vector>(p, kVicDelta);
  auto w = vic_op<T>(p, kVicW);
  auto gamma = vic_op<T>(p, kVicGamma);
  auto area = vic_op<T>(p, kVicArea);
  auto vol = vic_op<T>(p, kVicVol);
  auto work_lo = vic_op<T>(p, kVicWorkLo);
  auto work_hi = vic_op<T>(p, kVicWorkHi);
  auto a = vic_op<Matrix>(p, kVicA);
  auto b = vic_op<Matrix>(p, kVicB);
  auto c = vic_op<Matrix>(p, kVicC);
  int nlayer = L.nlayer, stride2 = L.stride2;
  if (vic_skipped<T>(p)) return;
  if (vol[i * stride2] == 0) {
    // Covered rows have no control volume or exchange with adjacent rows.
    a[i].setIdentity();
    a[i] /= dt;
    b[i].setZero();
    c[i].setZero();
    delta[i].setZero();
    return;
  }
  if constexpr (N == 3) {
    // one call site, periodic a runtime flag: two sites (a periodic and a
    // closed one) let nvcc emit vic_assemble_impl<T, 3> as a separate device
    // function, whose registers (213 for float) exceed this kernel's cap
    vic_assemble_partial_impl(a, b, c, w, gamma, area, vol, work_lo, work_hi, i,
                              0, nlayer - 1, dt, grav, dir, L.ny, L.stride1,
                              stride2, /*first_block=*/true,
                              /*last_block=*/true, du, delta, periodic);
  } else {
    vic_assemble_full_impl(a, b, c, w, gamma, area, vol, work_lo, work_hi, i, 0,
                           nlayer - 1, dt, grav, dir, L.ny, L.stride1, stride2,
                           /*first_block=*/true, /*last_block=*/true, periodic);
  }
}

//! the input screen of one column: du, w (every row) and gamma finite
template <typename T>
DISPATCH_MACRO bool vic_column_finite(char* const* p, VicLayout const& L) {
  auto du = vic_op<T>(p, kVicDu);
  auto w = vic_op<T>(p, kVicW);
  auto gamma = vic_op<T>(p, kVicGamma);
  int nvar = ICY + L.ny;
  for (int i = 0; i < L.nlayer; ++i) {
    if (!std::isfinite(gamma[i * L.stride2])) return false;
    for (int n = 0; n < nvar; ++n) {
      int k = n * L.stride1 + i * L.stride2;
      if (!std::isfinite(du[k]) || !std::isfinite(w[k])) return false;
    }
  }
  return true;
}

//! the Woodbury correction of one column (#369's wall third points): the
//! rank-2 update y -= Z (I + V^T Z)^{-1} V^T y with y = delta and Z = (z0,
//! z1) after the back substitution.
template <typename T, int N>
DISPATCH_MACRO void vic_woodbury_column(char* const* p, int nlayer, double dt) {
  using Vector = Eigen::Matrix<T, N, 1>;
  auto y = vic_op<Vector>(p, kVicDelta);
  auto z0 = vic_op<Vector>(p, kVicZ0);
  auto z1 = vic_op<Vector>(p, kVicZ1);
  T k0 = -vic_op<T>(p, kVicKt0)[0] / T(dt);  // a tensor / a scalar, in T
  T k1 = -vic_op<T>(p, kVicKt1)[0] / T(dt);
  int i0 = 2, i1 = nlayer - 3;
  T m00 = T(1.) + k0 * z0[i0](0), m01 = k0 * z1[i0](0);
  T m10 = k1 * z0[i1](0), m11 = T(1.) + k1 * z1[i1](0);
  T r0 = k0 * y[i0](0), r1 = k1 * y[i1](0);
  T det = m00 * m11 - m01 * m10;
  T al0 = (m11 * r0 - m01 * r1) / det, al1 = (m00 * r1 - m10 * r0) / det;
  for (int i = 0; i < nlayer; ++i) {
    for (int row = 0; row < N; ++row) {
      y[i](row) -= z0[i](row) * al0;
      y[i](row) -= z1[i](row) * al1;
    }
  }
}

//! the column solve: forward sweep and back substitution. K = 2 (Woodbury):
//! the same factorisation also solves the unit E rows at the two wall cells
template <typename T, int N, int K>
DISPATCH_MACRO void vic_solve_column(char* const* p, VicLayout const& L,
                                     double dt, int dir) {
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto a = vic_op<Matrix>(p, kVicA);
  auto b = vic_op<Matrix>(p, kVicB);
  auto c = vic_op<Matrix>(p, kVicC);
  auto delta = vic_op<Vector>(p, kVicDelta);
  Vector *z0 = nullptr, *z1 = nullptr;
  if constexpr (K == 2) {
    z0 = vic_op<Vector>(p, kVicZ0);
    z1 = vic_op<Vector>(p, kVicZ1);
  }
  int nlayer = L.nlayer;
  auto status = vic_op<T>(p, kVicStatus);
  int32_t bits = static_cast<int32_t>(status[0]);
  if (bits & kVicSkipColumn) return;
  if (!vic_column_finite<T>(p, L)) bits |= kVicInputNonfinite;
  // partial: delta holds the assembly's m_t right-hand-side term
  if (!ForwardSweep<K>(a, b, c, delta, du, dt, 0, nlayer - 1, dir, L.ny,
                       L.stride1, L.stride2, /*first_block=*/true,
                       /*last_block=*/true, N == 3, z0, z1, 0, nlayer - 1)) {
    status[0] = static_cast<T>(bits | kVicSingular);
    return;
  }
  vic_backward_substitute(a, delta, 0, nlayer - 1, z0, z1);
  if constexpr (K == 2) vic_woodbury_column<T, N>(p, nlayer, dt);
  for (int i = 0; i < nlayer; ++i)
    for (int row = 0; row < N; ++row)
      if (!std::isfinite(delta[i](row))) bits |= kVicResultNonfinite;
  status[0] = static_cast<T>(bits);
}

//! the cyclic solve of one periodic line (vic_cyclic_impl.h), with the
//! column's status as vic_solve_column's
template <typename T, int N>
DISPATCH_MACRO void vic_solve_cyclic_column(char* const* p, VicLayout const& L,
                                            double dt, int dir) {
  using Matrix = Eigen::Matrix<T, N, N>;
  using Vector = Eigen::Matrix<T, N, 1>;
  auto status = vic_op<T>(p, kVicStatus);
  int32_t bits = static_cast<int32_t>(status[0]);
  if (bits & kVicSkipColumn) return;
  if (!vic_column_finite<T>(p, L)) bits |= kVicInputNonfinite;
  if (!vic_cyclic_sweep<T, N>(
          vic_op<Matrix>(p, kVicA), vic_op<Matrix>(p, kVicB),
          vic_op<Matrix>(p, kVicC), vic_op<Vector>(p, kVicDelta),
          vic_op<T>(p, kVicDu), dt, L.nlayer, dir, L.ny, L.stride1,
          L.stride2)) {
    status[0] = static_cast<T>(bits | kVicSingular);
    return;
  }
  status[0] = static_cast<T>(bits);
}

//! a periodic line's seam transfer (task c2): the mass the solved line
//! moves per step through the face between its last cell (image: ghost -1)
//! and cell 0, dt A F with F the mass row of the face flux increment of the
//! operator, F = (m_n,-1 + m_n,0) / 2 + |A|_0 . (x_-1 - x_0) / 2 (the
//! flux Jacobian's mass row is e_{m_n}), |A| the Roe dissipation the
//! assembly built at that face. Partial matrix: the m_t entries of x are
//! v_t drho + q_t, as the assembly's fold. Reads du before the column pass
//! changes it
template <typename T, int N>
VIC_FORCEINLINE DISPATCH_MACRO T vic_seam_transfer(char* const* p,
                                                   VicLayout const& L,
                                                   double dt, int dir) {
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto w = vic_op<T>(p, kVicW);
  auto gamma = vic_op<T>(p, kVicGamma);
  auto area = vic_op<T>(p, kVicArea);
  auto delta = vic_op<Vector>(p, kVicDelta);
  int s1 = L.stride1, s2 = L.stride2, top = L.nlayer - 1;
  T wl[5], wr[5], prim[5];
  CopyPrimitives(wl, wr, w, 0, s1, s2, L.ny);
  T gm1 = 0.5 * (gamma[-s2] + gamma[0]) - 1.;
  RoeAverage(prim, gm1, wl, wr);
  T cs = SoundSpeed(prim, gm1);
  Eigen::Matrix<T, 5, 1> Lambda;
  Eigenvalue(Lambda, prim[IVX + dir], cs);
  Eigen::Matrix<T, 5, 5> R, Ri;
  Eigenvector(R, Ri, prim, cs, gm1, dir);
  Eigen::Matrix<T, 5, 5> Am = R * Lambda.asDiagonal() * Ri;
  auto expand = [&](int j) {  // cell j's solution in the 5-row basis
    Eigen::Matrix<T, 5, 1> x;
    if constexpr (N == 5) {
      x = delta[j];
    } else {
      T drho = du[IDN * s1 + j * s2];
      for (int n = 0; n < L.ny; ++n) drho += du[(ICY + n) * s1 + j * s2];
      x(0) = delta[j](0);
      x(1) = delta[j](1);
      x(4) = delta[j](2);
      for (int k = 0; k < 2; ++k) {
        int m = IVX + (dir + 1 + k) % 3;
        T v = w[m * s1 + j * s2];
        x(2 + k) = v * x(0) + (du[m * s1 + j * s2] - v * drho);
      }
    }
    return x;
  };
  Eigen::Matrix<T, 5, 1> xl = expand(top), xr = expand(0);
  T F = 0.5 * (xl(1) + xr(1)) + 0.5 * Am.row(0).dot(xl - xr);
  return T(dt) * area[0] * F;
}

//! the redistribution's serial column pass, per fluid segment: constituents
//! (and, for the partial matrix, the tangential momenta). It writes mass_fix
//! and the m_t rows of du, which vic_redistribute_one does not touch. A
//! periodic line (no embedded boundary) is one segment with a seam
template <typename T, int N>
DISPATCH_MACRO void vic_redistribute_column(char* const* p, VicLayout const& L,
                                            int dir, bool periodic = false,
                                            double dt = 0.) {
  using Vector = Eigen::Matrix<T, N, 1>;
  auto du = vic_op<T>(p, kVicDu);
  auto mass_fix = vic_op<T>(p, kVicMassFix);
  auto w = vic_op<T>(p, kVicW);
  auto vol = vic_op<T>(p, kVicVol);
  auto delta = vic_op<Vector>(p, kVicDelta);
  int nlayer = L.nlayer, stride1 = L.stride1, stride2 = L.stride2;
  if (vic_skipped<T>(p)) return;
  auto area = vic_op<T>(p, kVicArea);
  if (periodic) {
    T M0 = vic_seam_transfer<T, N>(p, L, dt, dir);
    vic_constituent_column<T, N>(du, w, mass_fix, delta, vol, nlayer, dir, L.ny,
                                 stride1, stride2, true, M0);
    if constexpr (N == 3)
      vic_tangential_momentum_column(du, w, mass_fix, vol, nlayer, dir, stride1,
                                     stride2, true);
    return;
  }
  for (int lo = 0; lo < nlayer;) {
    if (vol[lo * stride2] == 0) {
      ++lo;
      continue;
    }
    int hi = lo + 1;
    while (hi < nlayer && area[hi * stride2] > 0 && vol[hi * stride2] > 0) ++hi;
    vic_constituent_column<T, N>(
        du + lo * stride2, w + lo * stride2, mass_fix + lo * stride2,
        delta + lo, vol + lo * stride2, hi - lo, dir, L.ny, stride1, stride2);
    if constexpr (N == 3)
      vic_tangential_momentum_column(
          du + lo * stride2, w + lo * stride2, mass_fix + lo * stride2,
          vol + lo * stride2, hi - lo, dir, stride1, stride2);
    lo = hi;
  }
}

//! the redistribution of fluid cell i
template <typename T, int N>
DISPATCH_MACRO void vic_redistribute_one(char* const* p, VicLayout const& L,
                                         int i, int dir) {
  using Vector = Eigen::Matrix<T, N, 1>;
  if (vic_skipped<T>(p) || vic_op<T>(p, kVicVol)[i * L.stride2] == 0) return;
  vic_redistribute_cell(vic_op<T>(p, kVicDu), vic_op<T>(p, kVicMassFix),
                        vic_op<Vector>(p, kVicDelta), i, dir, L.ny, L.stride1,
                        L.stride2);
}

//! One VIC stage for N x N blocks, on the launcher's columns. Launch provides
//!   columns<NOPS, NT>(iter, f): f(p) once per column, p the column's operand
//!     pointers (NT: CUDA threads per block);
//!   cells<NOPS>(iter, nlayer, f): f(p, i) once per (column, layer).
//! On a CPU every column runs its cells in order, as one serial loop.
template <class Launch, typename T, int N>
void vic_stage_run(at::TensorIterator& iter, VicLayout L,
                   VicParams const& prm) {
  double host_dt = prm.dt, grav = prm.grav;
  // V3 C4: a captured stage's kernels read the device dt (the same double),
  // so its graph replays with whatever dt the executor wrote there
  double const* dt_device = prm.dt_device;
  int dir = prm.dir;
  bool periodic = prm.periodic;
  switch (prm.stage) {
    case VicStage::assemble:
      Launch::template cells<kVicStatus + 1>(
          iter, L.nlayer, [=] DISPATCH_MACRO(char* const* p, int i) {
            double dt = dt_device ? *dt_device : host_dt;
            vic_assemble_cell<T, N>(p, L, i, dt, grav, dir, periodic);
          });
      break;
    case VicStage::solve:
      if (periodic)  // the cyclic solve: Woodbury's N + 1 + N columns
        Launch::template columns<kVicStatus + 1, 64>(
            iter, [=] DISPATCH_MACRO(char* const* p) {
              double dt = dt_device ? *dt_device : host_dt;
              vic_solve_cyclic_column<T, N>(p, L, dt, dir);
            });
      else if (prm.woodbury)  // 64 threads per block: more registers per thread
        Launch::template columns<kVicKt1 + 1, 64>(
            iter, [=] DISPATCH_MACRO(char* const* p) {
              double dt = dt_device ? *dt_device : host_dt;
              vic_solve_column<T, N, 2>(p, L, dt, dir);
            });
      else
        Launch::template columns<kVicStatus + 1, 128>(
            iter, [=] DISPATCH_MACRO(char* const* p) {
              double dt = dt_device ? *dt_device : host_dt;
              vic_solve_column<T, N, 0>(p, L, dt, dir);
            });
      break;
    case VicStage::redistribute:
      Launch::template redistribute<kVicStatus + 1>(
          iter, L.nlayer,
          [=] DISPATCH_MACRO(char* const* p) {
            double dt = dt_device ? *dt_device : host_dt;
            vic_redistribute_column<T, N>(p, L, dir, periodic, dt);
          },
          [=] DISPATCH_MACRO(char* const* p, int i) {
            vic_redistribute_one<T, N>(p, L, i, dir);
          });
      break;
  }
}

//! the one VIC kernel definition; CpuColumns and CudaColumns instantiate it
template <class Launch>
void vic_stage(at::TensorIterator& iter, VicParams const& prm) {
  TORCH_CHECK(prm.n == 3 || prm.n == 5, "VIC blocks are 3x3 or 5x5");
  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "vic_stage", [&] {
    VicLayout L;
    L.nlayer = at::native::ensure_nonempty_size(iter.output(), 3);
    L.ny = at::native::ensure_nonempty_size(iter.output(), 0) - ICY;
    L.stride1 = at::native::ensure_nonempty_stride(iter.output(), 0);
    L.stride2 = at::native::ensure_nonempty_stride(iter.output(), 3);
    if (prm.n == 3)
      vic_stage_run<Launch, scalar_t, 3>(iter, L, prm);
    else
      vic_stage_run<Launch, scalar_t, 5>(iter, L, prm);
  });
}

}  // namespace snap
