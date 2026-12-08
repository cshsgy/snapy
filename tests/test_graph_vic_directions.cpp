// external
#include <gtest/gtest.h>

// C/C++
#include <cstdio>
#include <fstream>
#include <string>

// POSIX
#include <unistd.h>

// torch
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/mesh/stage_executor.hpp>

// tests
#include "cuda_test_gate.hpp"

using namespace snap;

// The horizontal VIC sweeps (implicit-directions [1, 2], [1, 3], [1, 2, 3])
// under the stage executor on CUDA:
// (1) they capture like the x1 sweep: no host synchronisation inside the
//     stage (a strict cuda-graph block captures every stage, runs no eager
//     segment, and equals an eager block bitwise);
// (2) execution: auto degrades to eager when a capture fails, instead of
//     raising (a capture fault is injected with a real synchronising
//     host-to-device copy inside the capture pass).
// Without CUDA every test skips.
namespace {

std::string deck(char const* execution, bool strict, char const* dirs,
                 int nx3) {
  char buf[2048];
  std::snprintf(
      buf, sizeof(buf), R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - name: dry
    composition: {O: 0.4200039819342909, N: 1.560014790041652, Ar: 0.01}
    cv_R: 2.5
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 6400., x2min: 0., x2max: 1600., x3min: 0., x3max: %d.}
  cells: {nx1: 32, nx2: 16, nx3: %d, nghost: 3}
distribute: {layout: slab, nb2: 1, nb3: 1, verbose: false}
dynamics:
  equation-of-state:
    type: ideal-moist
    limiter: false
    density-floor: 1.e-10
    pressure-floor: 1.e-10
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: hllc}
boundary-condition:
  external:
    x1-inner: reflecting
    x1-outer: reflecting
    x2-inner: periodic
    x2-outer: periodic
    x3-inner: periodic
    x3-outer: periodic
integration:
  type: rk3
  cfl: 0.9
  implicit-scheme: 9
  implicit-directions: %s
  nlim: 1
  ncycle_out: 0
  execution: %s
  execution-strict: %s
forcing:
  const-gravity: {grav1: -9.8}
)",
      nx3 > 1 ? 100 * nx3 : 1, nx3, dirs, execution,
      std::string(execution) == "cuda-graph" && strict ? "true" : "false");
  return buf;
}

MeshBlock make_block(char const* execution, Variables& vars, char const* dirs,
                     int nx3, bool strict = true) {
  char fname[] = "/tmp/test-graph-vic-directions-XXXXXX";
  int fd = mkstemp(fname);
  EXPECT_NE(fd, -1);
  if (fd != -1) close(fd);
  std::ofstream(fname) << deck(execution, strict, dirs, nx3);
  auto block = MeshBlock(MeshBlockOptionsImpl::from_yaml(fname));
  std::remove(fname);
  block->to(torch::Device(torch::kCUDA, 0));
  auto coord = block->pcoord;
  auto z = coord->x1v.view({1, 1, -1});
  auto x = coord->x2v.view({1, -1, 1});
  auto y = coord->x3v.view({-1, 1, 1});
  auto w = torch::zeros({block->phydro->peos->nvar(), coord->options->nc3(),
                         coord->options->nc2(), coord->options->nc1()},
                        coord->x1v.options());
  // a stratified column with a warm bump: flow along every direction
  w[IDN] = 1.2 * torch::exp(-z / 8000.) + 0. * x + 0. * y;
  w[IPR] = 1.e5 * torch::exp(-z / 8000.) *
           (1. + 0.02 * torch::exp(-((x - 800.) * (x - 800.) +
                                     (y - 400.) * (y - 400.) +
                                     (z - 2000.) * (z - 2000.)) /
                                   1.e5));
  vars["hydro_w"] = w;
  block->initialize(vars);
  return block;
}

// horizontal acoustic Courant ~ 4: the sweeps carry the step
double step_dt() { return 4. * 100. / 347.; }

void graph_equals_eager(char const* dirs, int nx3) {
  Variables gvars, evars;
  auto graph = make_block("cuda-graph", gvars, dirs, nx3);
  auto eager = make_block("eager", evars, dirs, nx3);
  ASSERT_TRUE(graph->execution_capability(gvars).eager_reasons.empty())
      << "the deck must capture, or this test gates nothing";
  int nstage = graph->pintg->stages.size();
  for (int n = 1; n <= 3; ++n) {
    double dt = step_dt() * (1. + 0.1 * n);
    for (int s = 0; s < nstage; ++s) {
      graph->forward(gvars, dt, s);  // RED: cudaErrorStreamCaptureUnsupported
      eager->forward(evars, dt, s);
    }
    ASSERT_TRUE(torch::equal(gvars.at("hydro_u"), evars.at("hydro_u")))
        << dirs << ": step " << n << ": graph != eager";
  }
  auto report = graph->execution_report();
  EXPECT_EQ(report.at("captures"), nstage) << dirs;
  EXPECT_EQ(report.at("eager"), 0) << dirs;
  EXPECT_GT(report.at("replays"), 0) << dirs;
}

}  // namespace

TEST(GraphVicDirections, x2_sweep_captures) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  graph_equals_eager("[1, 2]", 1);
}

TEST(GraphVicDirections, x3_sweep_captures) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  graph_equals_eager("[1, 3]", 8);
}

TEST(GraphVicDirections, x2_x3_sweeps_capture) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  graph_equals_eager("[1, 2, 3]", 8);
}

// execution: auto, a capture that fails for a reason no configuration check
// names: the block runs the stage eagerly (equal to an eager block, bitwise),
// logs the reason and keeps running eager; it never raises
TEST(GraphVicDirections, auto_falls_back_to_eager_when_capture_fails) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  Variables avars, evars;
  auto autob = make_block("auto", avars, "[1, 2]", 1, false);
  auto eager = make_block("eager", evars, "[1, 2]", 1);
  int nstage = autob->pintg->stages.size();
  StageExecutor::inject_capture_fault_for_testing(true);
  struct Off {
    ~Off() { StageExecutor::inject_capture_fault_for_testing(false); }
  } off;
  for (int n = 1; n <= 2; ++n) {
    double dt = step_dt();
    for (int s = 0; s < nstage; ++s) {
      ASSERT_NO_THROW(autob->forward(avars, dt, s)) << "step " << n;
      eager->forward(evars, dt, s);
    }
    ASSERT_TRUE(torch::equal(avars.at("hydro_u"), evars.at("hydro_u")))
        << "step " << n << ": the fallback != eager";
  }
  auto report = autob->execution_report();
  EXPECT_EQ(report.at("captures"), 0);
  EXPECT_GT(report.at("eager"), 0);
  auto why = autob->execution_capability(avars).eager_reasons;
  bool named = false;
  for (auto const& r : why) named |= r.find("a capture failed") == 0;
  EXPECT_TRUE(named) << "the fallback reason is not reported";
}

// a strict block keeps raising: strict means "a graph or an error"
TEST(GraphVicDirections, strict_capture_failure_still_raises) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  Variables vars;
  auto block = make_block("cuda-graph", vars, "[1, 2]", 1, true);
  StageExecutor::inject_capture_fault_for_testing(true);
  struct Off {
    ~Off() { StageExecutor::inject_capture_fault_for_testing(false); }
  } off;
  EXPECT_THROW(block->forward(vars, step_dt(), 0), c10::Error);
}
