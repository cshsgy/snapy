#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/cuda/thread_constants.h>
#include <c10/cuda/CUDAGuard.h>
#include <thrust/tuple.h>

#include <ATen/native/cuda/Loops.cuh>
#include <cmath>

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

// R2-5 (happysky19/snapy#13): the FP32 delta-form stage of a vapour row and
// its condensate as a pair, conserving their stored sum. Each row's stage
// value is formed in FP64 from the FP32 operands (the delta form, w0 + w1 = 1,
// so a pair at rest is exactly unchanged); the condensate is cast to FP32
// first and the vapour absorbs the condensate's cast residual before its own
// cast, so the stored v + c differs from the FP64 pair sum by at most half
// an ulp of the vapour row, without the per-row cast bias of two
// independent casts (the +2.6e-6 water-mass share of the combine over
// 1000 s on the Bryan deck). gpu_kernel_multiple_outputs takes a
// __host__ __device__ lambda (GPU_LAMBDA), not a functor.
void rk_stage_pair_cuda(const at::Tensor& initial, at::Tensor& state,
                        const at::Tensor& tendency, double w0, double w1,
                        double w2, int64_t iv, int64_t ic) {
  TORCH_CHECK(state.scalar_type() == at::kFloat,
              "rk_stage_pair: the pair form is the perturbation form's FP32 "
              "stage; got ",
              state.scalar_type());
  // the delta form u0 + w1 (u1 - u0) + w2 du stands for the weighted form
  // w0 u0 + w1 u1 + w2 du only when w0 + w1 = 1 (every Shu-Osher stage)
  TORCH_CHECK(std::abs(w0 + w1 - 1.) < 1.e-14,
              "rk_stage_pair: the delta form needs w0 + w1 = 1, got w0 = ", w0,
              ", w1 = ", w1);
  TORCH_CHECK(iv >= 0 && ic >= 0 && iv != ic && iv < state.size(0) &&
                  ic < state.size(0),
              "rk_stage_pair: rows ", iv, ", ", ic, " outside ", state.size(0));
  c10::cuda::CUDAGuard guard(state.device());
  // select views of the rows (the config keeps references, no allocation)
  auto v = state.select(0, iv), c = state.select(0, ic);
  auto iv0 = initial.select(0, iv), tv = tendency.select(0, iv);
  auto ic0 = initial.select(0, ic), tc = tendency.select(0, ic);
  auto iter = at::TensorIteratorConfig()
                  .add_output(v)
                  .add_output(c)
                  .add_const_input(iv0)
                  .add_const_input(v)
                  .add_const_input(tv)
                  .add_const_input(ic0)
                  .add_const_input(c)
                  .add_const_input(tc)
                  .build();
  at::native::gpu_kernel_multiple_outputs(
      iter,
      [w1, w2] GPU_LAMBDA(float iv, float sv, float tv, float ic, float sc,
                          float tc) -> thrust::tuple<float, float> {
        double v64 =
            (double)iv + w1 * ((double)sv - (double)iv) + w2 * (double)tv;
        double c64 =
            (double)ic + w1 * ((double)sc - (double)ic) + w2 * (double)tc;
        float c32 = (float)c64;
        float v32 = (float)(v64 - ((double)c32 - c64));
        return thrust::make_tuple(v32, c32);
      });
}

}  // namespace

namespace at::native {

REGISTER_CUDA_DISPATCH(call_rk_stage, &rk_stage_cuda);
REGISTER_CUDA_DISPATCH(call_rk_stage_pair, &rk_stage_pair_cuda);

}  // namespace at::native
