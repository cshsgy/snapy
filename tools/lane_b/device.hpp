#pragma once

#include <torch/types.h>
#include <configure.h>

namespace snap::lane_b {

// Compact faces are indexed (k,j,i) in the registered interior, including
// the outer face in the swept direction. State arrays are row-last.
struct FaceGrid {
  int nk, nj, ni, first, sk, sj;
  int count() const { return nk * nj * ni; }
};

struct DeviceMemory {
  int64_t allocated = 0, peak_allocated = 0, reserved = 0, peak_reserved = 0;
  size_t runtime_free = 0, runtime_total = 0;
};
#ifdef USE_CUDA
void cuda_donors(const torch::Tensor& input, const torch::Tensor& factors,
                 torch::Tensor& output, FaceGrid grid, int dim, int side);
void cuda_fan(const torch::Tensor& left, const torch::Tensor& right,
              const torch::Tensor& factors, torch::Tensor& output, FaceGrid grid);
void cuda_lines(const torch::Tensor& plus, const torch::Tensor& minus,
                const torch::Tensor& inverse, const torch::Tensor& carry,
                torch::Tensor& solved_plus, torch::Tensor& solved_minus);
void device_wait(const torch::Device& device);
void device_profile(const torch::Device& device, bool start);
DeviceMemory device_memory(const torch::Device& device, bool runtime = false);
#else
inline void device_wait(const torch::Device&) {}
inline void device_profile(const torch::Device&, bool) {}
inline DeviceMemory device_memory(const torch::Device&, bool = false) { return {}; }
#endif
}  // namespace snap::lane_b
