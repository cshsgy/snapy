// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

// snap
#include <snap/utils/loops.cuh>

#include "recon_dispatch.hpp"
#include "recon_faces.hpp"

namespace snap {

constexpr int kReconThreads = 256;
// Lanes read distinct coefficients from one read-only device table.
static __device__ const UniformWeno5 kDeviceUniformWeno5{};

template <typename Cell>
__global__ void C10_LAUNCH_BOUNDS_2(kReconThreads, 4)
    reconstruct_cells(Cell cell, int n) {
  if constexpr (Cell::wenoz) {
    // All lanes vote before the final block bounds check. One vote checks
    // both uniform tables for the whole block, including edits during replay.
    if (!cell.row_stride) {
      int j = threadIdx.x;
      cell.standard_z =
          __syncthreads_and(j >= kWeno5NuCoeff ||
                            cell.standard_coefficient(j, kDeviceUniformWeno5));
    }
  }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) cell(i);
}

void recon_faces_cuda(const at::Tensor& w, at::Tensor& faces, int dim,
                      int scheme, bool scale, const at::Tensor& cm,
                      const at::Tensor& cp, bool per_face, bool compact,
                      bool nonnegative) {
  at::cuda::CUDAGuard guard(w.device());
  launch_recon_faces(w, faces, dim, scheme, scale, cm, cp, per_face, compact,
                     nonnegative, [&](auto cell) {
                       auto blocks =
                           (w.numel() + kReconThreads - 1) / kReconThreads;
                       reconstruct_cells<<<blocks, kReconThreads, 0,
                                           at::cuda::getCurrentCUDAStream()>>>(
                           cell, w.numel());
                       C10_CUDA_KERNEL_LAUNCH_CHECK();
                     });
}

void face_floors_cuda(at::Tensor& faces, at::Tensor& masks, bool floor_thermo,
                      double density, double pressure) {
  at::cuda::CUDAGuard guard(faces.device());
  if (faces.numel() == 0) return;
  const int nvar = faces.size(1), spatial = faces.stride(1);
  const int64_t faces_stride = faces.stride(0);
  const int nface = 2 * spatial;
  auto* flags = masks.data_ptr<bool>();
  AT_DISPATCH_FLOATING_TYPES(faces.scalar_type(), "face_floors", [&] {
    auto* values = faces.data_ptr<scalar_t>();
    const scalar_t dmin = density, pmin = pressure;
    at::native::launch_legacy_kernel<256, 1>(nface, [=] __device__(int i) {
      // Each lane owns all variables on one side of a face.
      auto* v = values + (i / spatial) * faces_stride + i % spatial;
      int mask = i;
      if (floor_thermo) {
        auto& d = v[IDN * spatial];
        flags[mask] = below_face_floor(d, dmin);
        if (d <= dmin) d = dmin;
        mask += nface;
        if (nvar > IPR) {
          auto& p = v[IPR * spatial];
          flags[mask] = below_face_floor(p, pmin);
          if (p <= pmin) p = pmin;
          mask += nface;
        }
      }
      if (nvar > ICY) {
        bool changed = false;
        for (int k = ICY; k < nvar; ++k) {
          auto& y = v[k * spatial];
          changed |= y < scalar_t(0);
          if (y <= scalar_t(0)) y = scalar_t(0);
        }
        flags[mask] = changed;
      }
    });
  });
}

void restore_split_face_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub : iter.with_32bit_indexing()) restore_split_face_cuda(sub);
    return;
  }
  native::gpu_kernel<9>(
      iter, [] GPU_LAMBDA(char* const data[9], unsigned int offsets[9]) {
        auto& p = *reinterpret_cast<float*>(data[0] + offsets[0]);
        auto& rho = *reinterpret_cast<float*>(data[1] + offsets[1]);
        auto wide = [&](int i) {
          return *reinterpret_cast<const double*>(data[i] + offsets[i]);
        };
        double gauge = wide(6), delta = wide(5);
        double total_rho = rho + wide(7);
        bool good_p = (p + wide(4)) + gauge > 0.;
        bool good_rho = total_rho > 0.;
        p = good_p ? p + delta : delta - gauge;
        rho = good_rho ? total_rho : wide(8);
        *reinterpret_cast<bool*>(data[2] + offsets[2]) = !good_p;
        *reinterpret_cast<bool*>(data[3] + offsets[3]) = !good_rho;
      });
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_face_floors, &snap::face_floors_cuda);
REGISTER_CUDA_DISPATCH(call_restore_split_face, &snap::restore_split_face_cuda);
REGISTER_CUDA_DISPATCH(call_recon_faces, &snap::recon_faces_cuda);

}  // namespace at::native
