// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <c10/cuda/CUDAGuard.h>

// snap
#include <snap/utils/loops.cuh>

#include "riemann.hpp"
#include "riemann_kernels.h"

namespace snap {

// One CUDA loop for every face-function kind: N operands, each face is
// riemann_face<K, C, E>, C when the iterator carries riemann.central, E
// when it carries roe's LLF flag.
template <RiemannKind K, int N, bool C, bool E, bool U = false>
void riemann_cuda_loop(at::TensorIterator &iter, int dim,
                       RiemannParams const &params,
                       torch::Tensor const &inv_mu_ratio_m1,
                       torch::Tensor const &cv_ratio_m1,
                       torch::Tensor const &u0) {
  // the flux dtype (output 0): with u_eff the iterator mixes dtypes
  AT_DISPATCH_FLOATING_TYPES(iter.dtype(0), "riemann_cuda", [&]() {
    auto nhydro = at::native::ensure_nonempty_size(iter.output(0), 0);
    auto stride = at::native::ensure_nonempty_stride(iter.output(0), 0);
    bool moist = params.ideal_moist;
    RiemannArgs<scalar_t> a{
        dim,
        static_cast<int>(nhydro - ICY),
        static_cast<int>(stride),
        N - (C ? 1 : 0) - (E ? 1 : 0) - (U ? 1 : 0) == 8,
        moist,
        params.nvapor,
        scalar_t(params.gammad),
        moist ? inv_mu_ratio_m1.data_ptr<scalar_t>() : nullptr,
        moist ? cv_ratio_m1.data_ptr<scalar_t>() : nullptr,
        moist ? u0.data_ptr<scalar_t>() : nullptr,
        params.dir_yz};

    native::gpu_kernel<N>(
        iter, [=] GPU_LAMBDA(char *const data[N], unsigned int strides[N]) {
          scalar_t *p[(C ? 9 : 8) + (E ? 1 : 0) + (U ? 1 : 0)];
#pragma unroll
          for (int k = 0; k < N; ++k)
            p[k] = reinterpret_cast<scalar_t *>(data[k] + strides[k]);
          riemann_face<K, C, E, U>(p, a);
        });
  });
}

// Each side writes (energy, gamma, sound speed). The inputs are the two
// (density, residual pressure) pairs, the shared pressure and the EOS offset.
// residual: the energy of the residual pressure alone (the energy split)
template <typename Offset>
void dry_face_thermo_loop(at::TensorIterator &iter, double gm1, bool residual) {
  const float gamma = 1.f + static_cast<float>(gm1);
  // Match ATen CUDA division by a host scalar and its two rounded products.
  const float inv_gm1 = static_cast<float>(1. / gm1);
  native::gpu_kernel<12>(iter, [=] __device__(char *const data[12],
                                              unsigned int strides[12]) {
    auto at = [&](int k) -> float & {
      return *reinterpret_cast<float *>(data[k] + strides[k]);
    };
    float ref = at(10);
    float offset = *reinterpret_cast<const Offset *>(data[11] + strides[11]);
    for (int side = 0; side < 2; ++side) {
      float rho = at(6 + 2 * side);
      float p = at(7 + 2 * side) + ref;
      float pe = residual ? at(7 + 2 * side) : p;
      at(3 * side) = __fmul_rn(pe, inv_gm1) + __fmul_rn(rho, offset);
      at(3 * side + 1) = gamma;
      at(3 * side + 2) = sqrtf((gamma * p) / rho);
    }
  });
}

void dry_face_thermo_cuda(at::TensorIterator &iter, double gm1,
                          bool residual) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto &sub : iter.with_32bit_indexing())
      dry_face_thermo_cuda(sub, gm1, residual);
    return;
  }
  if (!iter.numel()) return;
  if (iter.dtype(11) == at::kDouble)
    dry_face_thermo_loop<double>(iter, gm1, residual);
  else
    dry_face_thermo_loop<float>(iter, gm1, residual);
}

void riemann_cuda(at::TensorIterator &iter, int kind, int dim,
                  RiemannParams const &params,
                  torch::Tensor const &inv_mu_ratio_m1,
                  torch::Tensor const &cv_ratio_m1, torch::Tensor const &u0) {
  at::cuda::CUDAGuard device_guard(iter.device());
  auto k = static_cast<RiemannKind>(kind);
  bool c = params.central;
#define SNAP_RIEMANN_CUDA(K, N)                                       \
  return c ? riemann_cuda_loop<K, N + 1, true, false>(                \
                 iter, dim, params, inv_mu_ratio_m1, cv_ratio_m1, u0) \
           : riemann_cuda_loop<K, N, false, false>(                   \
                 iter, dim, params, inv_mu_ratio_m1, cv_ratio_m1, u0)
  switch (k) {
    case RiemannKind::hllc: {
      // 7 operands, +1 with the face background, +1 with central, +1 with
      // u_eff (the energy split)
      bool bg = iter.ninputs() == 6, ue = params.ueff;
#define SNAP_HLLC_CUDA(BG, CC, UE)                                        \
  if (bg == BG && c == CC && ue == UE)                                    \
    return riemann_cuda_loop<RiemannKind::hllc, 7 + BG + CC + UE, CC, false, \
                             UE>(iter, dim, params, inv_mu_ratio_m1,      \
                                 cv_ratio_m1, u0)
      SNAP_HLLC_CUDA(false, false, false);
      SNAP_HLLC_CUDA(false, false, true);
      SNAP_HLLC_CUDA(false, true, false);
      SNAP_HLLC_CUDA(false, true, true);
      SNAP_HLLC_CUDA(true, false, false);
      SNAP_HLLC_CUDA(true, false, true);
      SNAP_HLLC_CUDA(true, true, false);
      SNAP_HLLC_CUDA(true, true, true);
#undef SNAP_HLLC_CUDA
      TORCH_CHECK(false, "[call_riemann] hllc operand count");
    }
    case RiemannKind::lmars:
      SNAP_RIEMANN_CUDA(RiemannKind::lmars, 6);
    case RiemannKind::roe:
      if (params.llf)
        return c ? riemann_cuda_loop<RiemannKind::roe, 9, true, true>(
                       iter, dim, params, inv_mu_ratio_m1, cv_ratio_m1, u0)
                 : riemann_cuda_loop<RiemannKind::roe, 8, false, true>(
                       iter, dim, params, inv_mu_ratio_m1, cv_ratio_m1, u0);
      SNAP_RIEMANN_CUDA(RiemannKind::roe, 7);
    case RiemannKind::shallow_roe:
      SNAP_RIEMANN_CUDA(RiemannKind::shallow_roe, 3);
    default:
      TORCH_CHECK(false, "[call_riemann] kind ", kind,
                  " is a torch formula, not a face function");
  }
#undef SNAP_RIEMANN_CUDA
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_dry_face_thermo, &snap::dry_face_thermo_cuda);
REGISTER_CUDA_DISPATCH(call_riemann, &snap::riemann_cuda);

}  // namespace at::native
