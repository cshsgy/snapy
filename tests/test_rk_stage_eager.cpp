// Lane 2 (perturbation form, FP32 end to end): the eager FP32 stage combine
// in MeshBlockImpl::stage_combine (meshblock_advance.cpp), the branch taken
// when the fused CUDA kernel is not (on CPU, or when the kernel's guards
// fail). For an FP32 state and w0 + w1 = 1 (every Shu-Osher stage) it forms
// the delta u0 + w1 (u1 - u0) + w2 du as
//   d = u1 - u0;  u0.add(d, w1).add(du, w2)
// with torch's add-with-alpha rounding (CANOE-136). That is the delta form
// of rk_stage.cu, not its operation order, so this path and the fused CUDA
// path are not bitwise; both leave a state at rest exactly unchanged on
// every stage, where the weighted form's FP32 weights 1/3 and 2/3 (which sum
// to 1 + 3e-8) move a third of the cells by one ulp on rk3's third stage
// (the control). The branch is a lambda inside stage_combine, so this test
// repeats its expression verbatim; the comment next to the branch points
// here.

// gtest
#include <gtest/gtest.h>

// torch
#include <torch/torch.h>

// harp
#include <harp/integrator/integrator.hpp>

namespace {

// the eager branch's expression, verbatim
void eager_delta(torch::Tensor const& initial, torch::Tensor& state,
                 torch::Tensor const& tendency, double w1, double w2) {
  auto d = state - initial;
  state.copy_(initial.add(d, w1).add(tendency, w2));
}

}  // namespace

TEST(RkStageEager, fp32_delta_on_cpu_is_exact_at_rest) {
  auto opts = harp::IntegratorOptionsImpl::create();
  opts->type("rk3");
  harp::Integrator intg(opts);
  torch::manual_seed(7);
  auto options = torch::device(torch::kCPU).dtype(torch::kFloat32);
  auto u0 = torch::randn({5, 1, 32, 64}, options) * 1.0e5;
  auto du = torch::randn({5, 1, 32, 64}, options) * 1.0e-3;
  for (int s = 0; s < static_cast<int>(intg->stages.size()); ++s) {
    auto const& w = intg->stages.at(s);
    // the branch's condition
    ASSERT_NEAR(w.wght0() + w.wght1(), 1., 1.e-14) << "stage " << s;
    // a state at rest (u1 = u0, du = 0) is unchanged exactly
    auto rest = u0.clone();
    eager_delta(u0, rest, torch::zeros_like(du), w.wght1(), w.wght2());
    EXPECT_TRUE(torch::equal(rest, u0)) << "stage " << s;
    EXPECT_EQ(rest.scalar_type(), torch::kFloat32) << "stage " << s;
    // a stepped state keeps the dtype and stays in place
    auto state = u0 + torch::randn({5, 1, 32, 64}, options);
    auto ptr = state.data_ptr();
    auto expected = u0.add(state - u0, w.wght1()).add(du, w.wght2());
    eager_delta(u0, state, du, w.wght1(), w.wght2());
    EXPECT_EQ(state.data_ptr(), ptr) << "stage " << s;
    EXPECT_TRUE(torch::equal(state, expected)) << "stage " << s;
    // the control: the weighted form w0 u0 + w1 u0 moves a state at rest on
    // the stage whose FP32 weights 1/3 and 2/3 do not sum to one (rk3's third)
    auto weighted = u0 * w.wght0() + u0 * w.wght1();
    if (s == 2) EXPECT_FALSE(torch::equal(weighted, u0)) << "stage " << s;
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
