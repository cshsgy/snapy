#pragma once

#include <ATen/core/ATen_fwd.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

using rk_stage_fn = void (*)(const Tensor& initial, Tensor& state,
                             const Tensor& tendency, double w0, double w1,
                             double w2);
DECLARE_DISPATCH(rk_stage_fn, call_rk_stage);

}  // namespace at::native
