// Lane 2 (perturbation form, FP32 end to end): the fused CUDA RK stage
// combine, call_rk_stage. FP64 is today's path: pyharp's Integrator::forward
// bitwise. FP32 is the perturbation form's state: the delta form
// u0 + w1 (u1 - u0) + w2 du (CANOE-136), bitwise with the same torch
// expression in the kernel's operation order, which leaves a state at rest
// exactly unchanged on every stage
// (the weighted form's FP32 weights 1/3 and 2/3 sum to 1 + 3e-8 and drift it).
// The weights are rk3's (all three stages), the operands carry a
// mantissa-filling spread of magnitudes.

// gtest
#include <gtest/gtest.h>

// harp
#include <harp/integrator/integrator.hpp>

// snap
#include <snap/mesh/rk_stage.hpp>

// tests
#include "cuda_test_gate.hpp"

namespace {

void expect_fused_matches_integrator(torch::Dtype dtype) {
  auto opts = harp::IntegratorOptionsImpl::create();
  opts->type("rk3");
  harp::Integrator intg(opts);
  torch::manual_seed(7);
  auto options = torch::device(torch::kCUDA).dtype(dtype);
  auto u0 = torch::randn({5, 1, 32, 64}, options) * 1.0e5;
  auto du = torch::randn({5, 1, 32, 64}, options) * 1.0e-3;
  auto state = u0 + torch::randn({5, 1, 32, 64}, options);
  for (int s = 0; s < static_cast<int>(intg->stages.size()); ++s) {
    auto expected = state.clone();
    intg->forward(s, u0, expected, du, expected);
    auto const& w = intg->stages.at(s);
    at::native::call_rk_stage(at::kCUDA, u0, state, du, w.wght0(), w.wght1(),
                              w.wght2());
    EXPECT_TRUE(torch::equal(state, expected)) << "stage " << s;
    EXPECT_EQ(state.scalar_type(), dtype) << "stage " << s;
  }
}

}  // namespace

TEST(RkStageDtypes, fp64_fused_is_pyharp_bitwise) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA build or device";
  expect_fused_matches_integrator(torch::kFloat64);
}

TEST(RkStageDtypes, fp32_fused_is_delta_form_bitwise_and_exact_at_rest) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA build or device";
  auto opts = harp::IntegratorOptionsImpl::create();
  opts->type("rk3");
  harp::Integrator intg(opts);
  torch::manual_seed(7);
  auto options = torch::device(torch::kCUDA).dtype(torch::kFloat32);
  auto u0 = torch::randn({5, 1, 32, 64}, options) * 1.0e5;
  auto du = torch::randn({5, 1, 32, 64}, options) * 1.0e-3;
  auto state = u0 + torch::randn({5, 1, 32, 64}, options);
  for (int s = 0; s < static_cast<int>(intg->stages.size()); ++s) {
    auto const& w = intg->stages.at(s);
    ASSERT_NEAR(w.wght0() + w.wght1(), 1., 1.e-14) << "stage " << s;
    // the delta form as torch ops in the kernel's own order, each product
    // and each sum rounded once (an add with alpha may fuse into an FMA):
    // u0 + ((u1 - u0) w1 + du w2), bitwise
    auto expected = u0 + ((state - u0) * w.wght1() + du * w.wght2());
    at::native::call_rk_stage(at::kCUDA, u0, state, du, w.wght0(), w.wght1(),
                              w.wght2());
    EXPECT_TRUE(torch::equal(state, expected)) << "stage " << s;
    EXPECT_EQ(state.scalar_type(), torch::kFloat32) << "stage " << s;
    // a state at rest (u1 = u0, du = 0) is unchanged exactly
    auto rest = u0.clone();
    at::native::call_rk_stage(at::kCUDA, u0, rest, torch::zeros_like(du),
                              w.wght0(), w.wght1(), w.wght2());
    EXPECT_TRUE(torch::equal(rest, u0)) << "stage " << s;
    // the control: the weighted form drifts a state at rest on the stage
    // whose FP32 weights do not sum to one (rk3's third)
    auto weighted = u0 * static_cast<float>(w.wght0()) +
                    u0 * static_cast<float>(w.wght1());
    if (static_cast<float>(w.wght0()) + static_cast<float>(w.wght1()) != 1.f)
      EXPECT_FALSE(torch::equal(weighted, u0)) << "stage " << s;
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
