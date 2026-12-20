#include <ATen/Dispatch.h>

#include <cmath>
#include <ATen/TensorIterator.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/native/cuda/Loops.cuh>

#include "rk_stage.hpp"

namespace {

// One weighted stage in the state's dtype. Pyharp's Integrator::forward
// multiplies each term by the double weight as a tensor-scalar product (the
// weight is cast to the tensor's dtype first, the product rounded once) and
// adds the terms in order: (w0 u0 + w1 u1) + w2 du. The kernel mirrors that
// rounding exactly in FP64, so the fused path stays bitwise with the
// integrator there; FP32 takes the delta form below instead.
//
// FP32 and w0 + w1 = 1 (every Shu-Osher stage): the delta form
//   u0 + w1 (u1 - u0) + w2 du
// instead. In FP32 the weights 1/3 and 2/3 of rk3's last stage are not
// representable: w0 + w1 = 1 + 3e-8, so the weighted form multiplies a state
// at rest by (1 + 3e-8) every step, a systematic drift of every departure row
// proportional to the row itself (CANOE-136: the biased rho'/theta' seed of
// the perturbation form's growth). The delta form leaves a state at rest
// exactly unchanged and rounds the weighted terms relative to the stage's
// own increment. FP64 keeps the weighted form, bitwise with the integrator.
template <typename scalar_t>
struct WeightedStage {
  scalar_t w0, w1, w2;
  bool delta;

  static __device__ double mul(double x, double y) { return __dmul_rn(x, y); }
  static __device__ float mul(float x, float y) { return __fmul_rn(x, y); }

  __device__ scalar_t operator()(scalar_t a, scalar_t b, scalar_t du) const {
    if (delta) return a + (mul(w1, b - a) + mul(w2, du));
    return (mul(w0, a) + mul(w1, b)) + mul(w2, du);
  }
};

void rk_stage_cuda(const at::Tensor& initial, at::Tensor& state,
                   const at::Tensor& tendency, double w0, double w1,
                   double w2) {
  c10::cuda::CUDAGuard guard(state.device());
  auto iter = at::TensorIteratorConfig()
                  .add_output(state)
                  .add_const_input(initial)
                  .add_const_input(state)
                  .add_const_input(tendency)
                  .build();
  // an FP32 state reaches this kernel only under dynamics.perturbation: the
  // caller (MeshBlockImpl::stage_combine) keeps a key-off FP32 state on the
  // integrator's path, so the delta form is the perturbation form's
  bool delta = state.scalar_type() == at::kFloat && std::abs(w0 + w1 - 1.) < 1.e-14;
  AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "rk_stage_cuda", [&] {
    at::native::gpu_kernel(
        iter, WeightedStage<scalar_t>{static_cast<scalar_t>(w0),
                                      static_cast<scalar_t>(w1),
                                      static_cast<scalar_t>(w2), delta});
  });
}

}  // namespace

namespace at::native {

REGISTER_CUDA_DISPATCH(call_rk_stage, &rk_stage_cuda);

}  // namespace at::native
