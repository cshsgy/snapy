#pragma once

#include <ATen/core/ATen_fwd.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

using rk_stage_fn = void (*)(const Tensor& initial, Tensor& state,
                             const Tensor& tendency, double w0, double w1,
                             double w2);
DECLARE_DISPATCH(rk_stage_fn, call_rk_stage);

// R2-5: the perturbation form's FP32 stage for one vapour row iv and its
// condensate row ic as a pair, conserving their stored sum: both rows are
// combined in FP64 (the delta form, w0 + w1 = 1), the condensate is cast
// first and the vapour absorbs the condensate's cast residual before its own
// cast. Runs on the pre-stage rows; the other rows take call_rk_stage.
using rk_stage_pair_fn = void (*)(const Tensor& initial, Tensor& state,
                                  const Tensor& tendency, double w0, double w1,
                                  double w2, int64_t iv, int64_t ic);
DECLARE_DISPATCH(rk_stage_pair_fn, call_rk_stage_pair);

}  // namespace at::native
