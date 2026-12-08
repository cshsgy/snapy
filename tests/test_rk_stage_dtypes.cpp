// Lane 2 (perturbation form, FP32 end to end): the fused CUDA RK stage
// combine, call_rk_stage, is pyharp's Integrator::forward bitwise in both
// dtypes the state can hold. FP64 is today's path (unchanged); FP32 is the
// perturbation form's state. The weights are rk3's (all three stages), the
// operands carry a mantissa-filling spread of magnitudes.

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

TEST(RkStageDtypes, fp32_fused_is_pyharp_bitwise) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA build or device";
  expect_fused_matches_integrator(torch::kFloat32);
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
