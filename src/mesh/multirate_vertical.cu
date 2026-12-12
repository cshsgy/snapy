// torch
#include <ATen/native/cuda/Loops.cuh>
#include <c10/cuda/CUDAGuard.h>

#include "multirate_vertical.hpp"
#include "multirate_vertical_impl.h"

namespace snap {

//! one thread per column
void fast_vertical_cuda(c10::Device device, FastVerticalArgs const& args) {
  at::cuda::CUDAGuard device_guard(device);
  int64_t ncol = (int64_t)args.nc3 * args.nc2;
  FastVerticalArgs a = args;
  at::native::launch_legacy_kernel<128, 1>(
      ncol, [=] __device__(int col) { fast_vertical_column(a, col); });
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_fast_vertical, &snap::fast_vertical_cuda);

}  // namespace at::native
