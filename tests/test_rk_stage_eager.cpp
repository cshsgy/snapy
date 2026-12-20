// Lane 2 (perturbation form, FP32 end to end): the eager FP32 stage combine
// MeshBlockImpl::rk_stage_delta (meshblock_advance.cpp), the branch
// stage_combine takes for the perturbation form's FP32 state when the fused
// CUDA kernel is not (on CPU, or when the kernel's guards fail). For
// w0 + w1 = 1 (every Shu-Osher stage) it forms the delta
// u0 + w1 (u1 - u0) + w2 du as
//   d = u1 - u0;  u0.add(d, w1).add(du, w2)
// with torch's add-with-alpha rounding (CANOE-136). That is the delta form
// of rk_stage.cu, not its operation order, so this path and the fused CUDA
// path are not bitwise; both leave a state at rest exactly unchanged on
// every stage, where the weighted form's FP32 weights 1/3 and 2/3 (which sum
// to 1 + 3e-8) move a third of the cells by one ulp on rk3's third stage
// (the control). The whole stage is not exact at rest in FP32 (the stored
// state departs from the FP64 reference by round-off, the t = 0 promise of
// test_fp32_init_departures.py), so the combine is tested on its own.

// C/C++
#include <limits>
#include <vector>

// gtest
#include <gtest/gtest.h>

// torch
#include <torch/torch.h>

// harp
#include <harp/integrator/integrator.hpp>

// snap
#include <snap/snap.h>

#include <snap/mesh/meshblock.hpp>
#include <snap/mesh/rk_stage.hpp>

// tests
#include "cuda_test_gate.hpp"

using snap::ICY;
using snap::MeshBlockImpl;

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
    MeshBlockImpl::rk_stage_delta(u0, rest, torch::zeros_like(du), w.wght1(),
                                  w.wght2());
    EXPECT_TRUE(torch::equal(rest, u0)) << "stage " << s;
    EXPECT_EQ(rest.scalar_type(), torch::kFloat32) << "stage " << s;
    // a stepped state keeps the dtype and stays in place
    auto state = u0 + torch::randn({5, 1, 32, 64}, options);
    auto ptr = state.data_ptr();
    auto expected = u0.add(state - u0, w.wght1()).add(du, w.wght2());
    MeshBlockImpl::rk_stage_delta(u0, state, du, w.wght1(), w.wght2());
    EXPECT_EQ(state.data_ptr(), ptr) << "stage " << s;
    EXPECT_TRUE(torch::equal(state, expected)) << "stage " << s;
    // the control: the weighted form w0 u0 + w1 u0 moves a state at rest on
    // the stage whose FP32 weights 1/3 and 2/3 do not sum to one (rk3's third)
    auto weighted = u0 * w.wght0() + u0 * w.wght1();
    if (s == 2) EXPECT_FALSE(torch::equal(weighted, u0)) << "stage " << s;
  }
}

// R2-5 (happysky19/snapy#13): the pair form of the FP32 delta-form stage for
// a hydro state whose two species rows are one vapour and its condensate
// (MeshBlockImpl::rk_stage_pair_rows): each row's stage value is formed in
// FP64, the condensate is cast first and the vapour absorbs the condensate's
// cast residual before its own cast, so the stored v + c equals the FP64
// pair sum to within one ulp of the vapour row in every cell (two
// independent casts leave a per-row bias). The other rows keep their delta
// form bitwise (rk_stage_delta on CPU, the fused kernel on CUDA). Checked on
// rk3's first stage (w0 = 0, w1 = 1) and last stage (w0 = 1/3, w1 = 2/3).
namespace {

// the FP32 ulp of |x|, in FP64
torch::Tensor ulp32(torch::Tensor const& x) {
  auto a = x.abs();
  auto inf = torch::full_like(a, std::numeric_limits<float>::infinity());
  return (torch::nextafter(a, inf) - a).to(torch::kFloat64);
}

// the pair stage on the device, the way stage_combine applies it: the pair
// rows by rk_stage_pair_rows, the other rows by the device's delta form
void pair_stage(torch::Tensor const& u0, torch::Tensor& state,
                torch::Tensor const& du, harp::IntegratorWeight const& w) {
  MeshBlockImpl::rk_stage_pair_rows(u0, state, du, w.wght0(), w.wght1(),
                                    w.wght2());
  auto head = state.narrow(0, 0, ICY);
  if (state.is_cuda())
    at::native::call_rk_stage(at::kCUDA, u0.narrow(0, 0, ICY), head,
                              du.narrow(0, 0, ICY), w.wght0(), w.wght1(),
                              w.wght2());
  else
    MeshBlockImpl::rk_stage_delta(u0.narrow(0, 0, ICY), head,
                                  du.narrow(0, 0, ICY), w.wght1(), w.wght2());
}

// the delta form of the other rows on the device, as stage_combine applies
// it without the pair (the fused kernel on CUDA, rk_stage_delta on CPU)
torch::Tensor head_reference(torch::Tensor const& u0,
                             torch::Tensor const& state,
                             torch::Tensor const& du,
                             harp::IntegratorWeight const& w) {
  auto expected = state.narrow(0, 0, ICY).clone();
  auto i0 = u0.narrow(0, 0, ICY), d0 = du.narrow(0, 0, ICY);
  if (state.is_cuda())
    at::native::call_rk_stage(at::kCUDA, i0, expected, d0, w.wght0(), w.wght1(),
                              w.wght2());
  else
    MeshBlockImpl::rk_stage_delta(i0, expected, d0, w.wght1(), w.wght2());
  return expected;
}

void expect_pair_conserves_stored_sum(torch::Device device) {
  auto opts = harp::IntegratorOptionsImpl::create();
  opts->type("rk3");
  harp::Integrator intg(opts);
  torch::manual_seed(11);
  auto options = torch::device(device).dtype(torch::kFloat32);
  auto f64 = torch::kFloat64;
  std::vector<int64_t> shape = {ICY + 2, 1, 16, 32};
  // hydro rows of O(1e5), the vapour of O(1e-2), the condensate of O(1e-4)
  // (a mantissa-filling spread), the increments a few ulps of each row
  auto u0 = torch::randn(shape, options) * 1.0e5;
  u0[ICY] = torch::randn({1, 16, 32}, options) * 1.0e-2;
  u0[ICY + 1] = torch::randn({1, 16, 32}, options).abs() * 1.0e-4;
  auto du = torch::randn(shape, options) * (u0.abs() * 1.0e-6);
  auto state1 = u0 + torch::randn(shape, options) * (u0.abs() * 1.0e-5);
  auto last = static_cast<int>(intg->stages.size()) - 1;
  for (int s : {0, last}) {
    auto const& w = intg->stages.at(s);
    // rk3's first stage w0 = 0, w1 = 1; its last w0 = 1/3, w1 = 2/3
    ASSERT_NEAR(w.wght0(), s == 0 ? 0. : 1. / 3., 1.e-15) << "stage " << s;
    ASSERT_NEAR(w.wght0() + w.wght1(), 1., 1.e-14) << "stage " << s;
    // the FP64 pair sum of the delta form from the FP32 operands
    auto iv = u0[ICY].to(f64), ic = u0[ICY + 1].to(f64);
    auto v64 = iv + (state1[ICY].to(f64) - iv) * w.wght1() +
               du[ICY].to(f64) * w.wght2();
    auto c64 = ic + (state1[ICY + 1].to(f64) - ic) * w.wght1() +
               du[ICY + 1].to(f64) * w.wght2();
    auto head = head_reference(u0, state1, du, w);
    auto state = state1.clone();
    auto ptr = state.data_ptr();
    pair_stage(u0, state, du, w);
    EXPECT_EQ(state.data_ptr(), ptr) << "stage " << s;
    EXPECT_EQ(state.scalar_type(), torch::kFloat32) << "stage " << s;
    // the stored pair sum within one ulp of the vapour row, every cell
    auto stored = state[ICY].to(f64) + state[ICY + 1].to(f64);
    auto err = (stored - (v64 + c64)).abs();
    auto bound = ulp32(state[ICY]);
    EXPECT_TRUE((err <= bound).all().item<bool>())
        << "stage " << s << " max err/ulp "
        << (err / bound).max().item<double>();
    // the condensate is the plain cast of its FP64 stage value
    EXPECT_TRUE(torch::equal(state[ICY + 1], c64.to(torch::kFloat32)))
        << "stage " << s;
    // the other rows: the delta form, bitwise
    EXPECT_TRUE(torch::equal(state.narrow(0, 0, ICY), head)) << "stage " << s;
    // a state at rest (u1 = u0, du = 0) is unchanged exactly, pair included
    auto rest = u0.clone();
    pair_stage(u0, rest, torch::zeros_like(du), w);
    EXPECT_TRUE(torch::equal(rest, u0)) << "stage " << s;
  }
  // the pair form refuses a state without exactly two species rows
  auto three = torch::randn({ICY + 3, 1, 16, 32}, options);
  auto three_state = three.clone();
  EXPECT_THROW(pair_stage(three, three_state, torch::zeros_like(three),
                          intg->stages.at(0)),
               c10::Error);
  // and FP64 rows, which would alias its FP64 work buffers: an FP64 state,
  // an FP64 initial with an FP32 state, an FP64 tendency with an FP32 state
  auto const& w0 = intg->stages.at(0);
  auto u64 = u0.to(f64);
  auto state64 = u64.clone();
  EXPECT_THROW(pair_stage(u64, state64, torch::zeros_like(u64), w0),
               c10::Error);
  auto state32 = u0.clone();
  EXPECT_THROW(
      MeshBlockImpl::rk_stage_pair_rows(u64, state32, torch::zeros_like(u0),
                                        w0.wght0(), w0.wght1(), w0.wght2()),
      c10::Error);
  EXPECT_THROW(
      MeshBlockImpl::rk_stage_pair_rows(u0, state32, torch::zeros_like(u64),
                                        w0.wght0(), w0.wght1(), w0.wght2()),
      c10::Error);
  EXPECT_TRUE(torch::equal(state32, u0));
}

}  // namespace

TEST(RkStageEager, fp32_pair_conserves_stored_sum_on_cpu) {
  expect_pair_conserves_stored_sum(torch::kCPU);
}

TEST(RkStageEager, fp32_pair_conserves_stored_sum_on_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA build or device";
  expect_pair_conserves_stored_sum(torch::kCUDA);
}

// R2-5 (b): the phase write-back of an FP32 vapour and its condensate
// (apply_phase_increments_pair_) conserves the stored pair sum: after one
// key-on write-back the stored vapour plus condensate change of every cell
// is zero to one FP32 unit of the vapour row; the condensate row is the one
// apply_phase_increments_ writes; cells with a zero increment are untouched.
TEST(RkStageEager, fp32_pair_write_back_conserves_stored_sum) {
  torch::manual_seed(13);
  auto options = torch::device(torch::kCPU).dtype(torch::kFloat32);
  auto f64 = torch::kFloat64;
  auto rows = torch::empty({2, 1, 16, 32}, options);
  // half the cells carry a vapour on the condensate's scale: there an
  // independent cast of each row misses the bound, the pair form does not
  auto scale = torch::where(torch::rand({1, 16, 32}, options) < 0.5,
                            torch::full({1, 16, 32}, 1.0e-2, options),
                            torch::full({1, 16, 32}, 1.0e-4, options));
  rows[0] = torch::randn({1, 16, 32}, options).abs() * scale;
  rows[1] = torch::randn({1, 16, 32}, options).abs() * 1.0e-4;
  // water-conserving increments, a quarter of the cells untouched
  auto inc = torch::empty({2, 1, 16, 32}, options);
  inc[1] = torch::randn({1, 16, 32}, options) * 1.0e-6;
  inc[1].masked_fill_(torch::rand({1, 16, 32}, options) < 0.25, 0.);
  inc[0] = -inc[1];
  auto before = rows.clone();
  auto reference = rows.clone();
  snap::apply_phase_increments_(reference, inc);
  snap::apply_phase_increments_pair_(rows, inc);
  EXPECT_EQ(rows.scalar_type(), torch::kFloat32);
  EXPECT_TRUE(torch::equal(rows[1], reference[1]));
  auto change = (rows[0].to(f64) + rows[1].to(f64)) -
                (before[0].to(f64) + before[1].to(f64));
  auto bound = ulp32(rows[0]);
  EXPECT_TRUE((change.abs() <= bound).all().item<bool>())
      << "max |change|/ulp " << (change.abs() / bound).max().item<double>();
  auto untouched = inc[1].eq(0);
  EXPECT_TRUE(torch::equal(rows[0].masked_select(untouched),
                           before[0].masked_select(untouched)));
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
