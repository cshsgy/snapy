#include "device.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_profiler_api.h>

namespace snap::lane_b {
namespace {

constexpr int kThreads = 128;
constexpr int kRows = 5;
constexpr int kWidth = 5;

__device__ int cell(int f, FaceGrid g) {
  return g.first + f % g.ni + (f / g.ni) % g.nj * g.sj +
         f / (g.ni * g.nj) * g.sk;
}

__global__ void frozen_weno_action(const double* input, const double* factors,
                                    double* output, FaceGrid grid, int rows,
                                    int stride, int side, int n) {
  int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= n) return;
  int idx = cell(f, grid);
  auto* coeff = factors + (f * 2 + side) * kRows * kWidth;
  auto* first = input + (idx + (side - 3) * stride) * rows;
  for (int row = 0; row < kRows; ++row) {
    double sum = 0.;
    for (int t = 0; t < kWidth; ++t)
      sum += coeff[row * kWidth + t] * first[t * stride * rows + row];
    output[idx * rows + row] = sum;
  }
}

__global__ void frozen_hllc_action(const double* left, const double* right,
                                    const double* factors, double* output,
                                    FaceGrid grid, int rows, int n) {
  int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= n) return;
  int idx = cell(f, grid) * rows;
  const auto* coeff = factors + f * 2 * kRows * rows;
  for (int row = 0; row < rows; ++row) {
    double sum = 0.;
    for (int side = 0; side < 2; ++side) {
      auto* state = (side == 0 ? left : right) + idx;
      for (int col = 0; col < kRows; ++col)
        sum += state[col] * coeff[(side * kRows + col) * rows + row];
    }
    output[idx + row] = sum;
  }
}

__global__ void compact_characteristic_lines(
    const double* plus, const double* minus, const double* inverse,
    const double* carry, double* solved_plus, double* solved_minus,
    int nline, int length) {
  int line = blockIdx.x * blockDim.x + threadIdx.x;
  if (line >= nline) return;
  int start = line * length;
  double p = 0., m = 0.;
  for (int i = 0; i < length; ++i) {
    int f = start + i, b = start + length - 1 - i;
    p = plus[f] * inverse[f] + p * carry[f];
    m = minus[b] * inverse[b] + m * carry[b];
    solved_plus[f] = p;
    solved_minus[b] = m;
  }
}

}  // namespace

void cuda_donors(const torch::Tensor& input, const torch::Tensor& factors,
                 torch::Tensor& output, FaceGrid grid, int dim, int side) {
  c10::cuda::CUDAGuard guard(input.device());
  int n = grid.count();
  auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  frozen_weno_action<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      input.data_ptr<double>(), factors.data_ptr<double>(), output.data_ptr<double>(),
      grid, input.size(-1), dim == 3 ? 1 : (dim == 1 ? grid.sk : grid.sj), side, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cuda_fan(const torch::Tensor& left, const torch::Tensor& right,
              const torch::Tensor& factors, torch::Tensor& output, FaceGrid grid) {
  c10::cuda::CUDAGuard guard(left.device());
  int n = grid.count();
  auto stream = at::cuda::getCurrentCUDAStream(left.get_device());
  frozen_hllc_action<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      left.data_ptr<double>(), right.data_ptr<double>(), factors.data_ptr<double>(),
      output.data_ptr<double>(), grid, left.size(-1), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cuda_lines(const torch::Tensor& plus, const torch::Tensor& minus,
                const torch::Tensor& inverse, const torch::Tensor& carry,
                torch::Tensor& solved_plus, torch::Tensor& solved_minus) {
  c10::cuda::CUDAGuard guard(plus.device());
  int length = plus.size(-1);
  int nline = plus.numel() / length;
  auto stream = at::cuda::getCurrentCUDAStream(plus.get_device());
  compact_characteristic_lines<<<(nline + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      plus.data_ptr<double>(), minus.data_ptr<double>(), inverse.data_ptr<double>(),
      carry.data_ptr<double>(), solved_plus.data_ptr<double>(),
      solved_minus.data_ptr<double>(), nline, length);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void device_wait(const torch::Device& device) {
  if (!device.is_cuda()) return;
  c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(cudaDeviceSynchronize());
}

void device_profile(const torch::Device& device, bool start) {
  if (!device.is_cuda()) return;
  c10::cuda::CUDAGuard guard(device);
  if (start) {
    C10_CUDA_CHECK(cudaProfilerStart());
  } else {
    C10_CUDA_CHECK(cudaProfilerStop());
  }
}

DeviceMemory device_memory(const torch::Device& device, bool runtime) {
  if (!device.is_cuda()) return {};
  c10::cuda::CUDAGuard guard(device);
  size_t free = 0, total = 0;
  if (runtime) C10_CUDA_CHECK(cudaMemGetInfo(&free, &total));
  auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device.index());
  return {stats.allocated_bytes[0].current, stats.allocated_bytes[0].peak,
          stats.reserved_bytes[0].current, stats.reserved_bytes[0].peak, free, total};
}

}  // namespace snap::lane_b
