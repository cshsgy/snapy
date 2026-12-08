// The VIC line operator along x2 and x3 (ImplicitHydroImpl::apply_direction):
// an x2 or x3 sweep reproduces the x1 solve of the transposed, rotated
// problem; lines with periodic ends conserve every row; the predicated FP64
// stage solves only the failed lines; and implicit-directions is validated.

#include <gtest/gtest.h>
#include <torch/torch.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <snap/implicit/implicit_hydro.hpp>
#include <snap/mesh/meshblock.hpp>

using namespace snap;

namespace {

//! a Cartesian block with nx = {nx1, nx2, nx3}, unit spacing, walls
//! (reflecting) on the faces of `wall_dir` (0: none) and periodic elsewhere
MeshBlock make_block(int nx1, int nx2, int nx3, int wall_dir, int scheme,
                     std::string const& dirs = "[1]", double grav1 = 0.,
                     std::string const& tag = "") {
  auto bc = [&](int d) {
    return std::string(d == wall_dir ? "reflecting" : "periodic");
  };
  std::string card =
      R"(
geometry:
  type: cartesian
  cells: {nx1: )" +
      std::to_string(nx1) + ", nx2: " + std::to_string(nx2) +
      ", nx3: " + std::to_string(nx3) + R"(, nghost: 3}
  bounds: {x1min: 0, x1max: )" +
      std::to_string(nx1) + ", x2min: 0, x2max: " + std::to_string(nx2) +
      ", x3min: 0, x3max: " + std::to_string(nx3) + R"(}
dynamics:
  equation-of-state: {type: ideal-gas, gammad: 1.4, weight: 0.029}
  reconstruct:
    vertical: {type: plm}
    horizontal: {type: plm}
  riemann-solver: {type: lmars}
forcing:
  const-gravity: {grav1: )" +
      std::to_string(grav1) +
      R"(}
integration: {type: rk3, implicit-scheme: )" +
      std::to_string(scheme) + ", implicit-directions: " + dirs + R"(, cfl: 0.5}
boundary-condition:
  external: {x1-inner: )" +
      bc(1) + ", x1-outer: " + bc(1) + ", x2-inner: " + bc(2) +
      ", x2-outer: " + bc(2) + ", x3-inner: " + bc(3) + ", x3-outer: " + bc(3) +
      R"(}
)";
  auto path = "test-vic-directions" + tag + "-" + std::to_string(nx1) + "-" +
              std::to_string(nx2) + "-" + std::to_string(nx3) + "-" +
              std::to_string(scheme) + ".yaml";
  {
    std::ofstream f(path);
    f << card;
  }
  auto opts = MeshBlockOptionsImpl::from_yaml(path);
  std::remove(path.c_str());
  return MeshBlock(opts);
}

//! the global tensor whose x_dir line layout is t (a tensor of the x1
//! layout, [nvar, n3, n2, n1]): the inverse of the operator's extraction
torch::Tensor x1_to_dir(torch::Tensor const& t, int dir) {
  if (dir == 1) return t.clone();
  std::vector<int64_t> inv = dir == 2 ? std::vector<int64_t>{0, 1, 3, 2}
                                      : std::vector<int64_t>{0, 3, 1, 2};
  std::array<int64_t, 3> rot = dir == 2 ? std::array<int64_t, 3>{IVY, IVZ, IVX}
                                        : std::array<int64_t, 3>{IVZ, IVX, IVY};
  auto back = t.permute(inv);
  auto out = back.clone().contiguous();
  for (int k = 0; k < 3; ++k) out[rot[k]].copy_(back[IVX + k]);
  return out;
}

//! a random primitive state and increment of the x1 layout
std::pair<torch::Tensor, torch::Tensor> random_state(at::IntArrayRef shape,
                                                     int seed) {
  torch::manual_seed(seed);
  auto o = torch::TensorOptions().dtype(torch::kFloat64);
  auto w = torch::zeros(shape, o);
  w[IDN] = 1. + 0.1 * torch::rand(w[IDN].sizes(), o);
  w.narrow(0, IVX, 3) = 10. * torch::randn(w.narrow(0, IVX, 3).sizes(), o);
  w[IPR] = 1.e5 * (1. + 0.1 * torch::rand(w[IPR].sizes(), o));
  auto du = torch::zeros(shape, o);
  du[IDN] = 1.e-3 * torch::randn(du[IDN].sizes(), o);
  du.narrow(0, IVX, 3) = 0.1 * torch::randn(du.narrow(0, IVX, 3).sizes(), o);
  du[IPR] = 1.e2 * torch::randn(du[IPR].sizes(), o);
  return {w, du};
}

//! acoustic Courant ~ 374 m/s * 0.02 s / 1 m = 7.5
constexpr double kDt = 0.02;

void expect_transposed_equal(int dir, int scheme) {
  int L = 12, A = 4, B = 4;  // the line, then the two column extents
  auto b1 = make_block(L, A, B, /*wall_dir=*/1, scheme, "[1]", 0., "x1");
  // the transposed block: x_dir is the line, walls on its faces
  MeshBlock bd = dir == 2 ? make_block(A, L, B, 2, scheme, "[1, 2]", 0., "x2")
                          : make_block(A, B, L, 3, scheme, "[1, 3]", 0., "x3");
  auto c1 = b1->pcoord->options;
  auto [w1, du1] =
      random_state({5, c1->nc3(), c1->nc2(), c1->nc1()}, 11 + scheme);
  auto wd = x1_to_dir(w1, dir), dud = x1_to_dir(du1, dir);
  auto cd = bd->pcoord->options;
  ASSERT_EQ(wd.sizes().vec(),
            (std::vector<int64_t>{5, cd->nc3(), cd->nc2(), cd->nc1()}));

  auto g1 = b1->phydro->peos->adiabatic_index(w1);
  auto gd = bd->phydro->peos->adiabatic_index(wd);
  auto du1_in = du1.clone();
  b1->phydro->picorr->apply_direction(1, du1, w1, g1, kDt);
  auto corr_d = bd->phydro->picorr->apply_direction(dir, dud, wd, gd, kDt);

  auto expect = x1_to_dir(du1, dir);
  auto diff = (dud - expect).abs().max().item<double>();
  auto scale = (expect - x1_to_dir(du1_in, dir)).abs().max().item<double>();
  std::printf(
      "[vic-directions] scheme %d dir %d: max |du_x%d - T(du_x1)| = %.3e, "
      "max |correction| = %.3e, bitwise %s\n",
      scheme, dir, dir, diff, scale, torch::equal(dud, expect) ? "yes" : "no");
  EXPECT_GT(scale, 0.);  // the solve changed du
  EXPECT_TRUE(torch::equal(dud, expect))
      << "scheme " << scheme << " dir " << dir << " max diff " << diff;
  EXPECT_TRUE(torch::allclose(corr_d, dud - x1_to_dir(du1_in, dir)));
}

}  // namespace

TEST(VicDirections, X2ReproducesX1FullMatrix) { expect_transposed_equal(2, 9); }
TEST(VicDirections, X3ReproducesX1FullMatrix) { expect_transposed_equal(3, 9); }
TEST(VicDirections, X2ReproducesX1PartialMatrix) {
  expect_transposed_equal(2, 1);
}
TEST(VicDirections, X3ReproducesX1PartialMatrix) {
  expect_transposed_equal(3, 1);
}

// Periodic (lagged) line ends: the face flux there keeps its explicit value,
// so the correction only moves each conserved quantity along the line
TEST(VicDirections, PeriodicLinesConserve) {
  for (int scheme : {1, 9}) {
    for (int dir : {2, 3}) {
      auto b = dir == 2 ? make_block(4, 16, 4, 1, scheme, "[1, 2]", -10.)
                        : make_block(4, 4, 16, 1, scheme, "[1, 3]", -10.);
      auto c = b->pcoord->options;
      auto [w, du] = random_state({5, c->nc3(), c->nc2(), c->nc1()}, 5);
      auto g = b->phydro->peos->adiabatic_index(w);
      auto in = du.clone();
      auto corr = b->phydro->picorr->apply_direction(dir, du, w, g, kDt);
      auto pc = b->pcoord;
      using namespace torch::indexing;
      auto inner = [&](torch::Tensor const& t) {
        return t.index({Slice(), Slice(pc->kl(), pc->ku() + 1),
                        Slice(pc->jl(), pc->ju() + 1),
                        Slice(pc->il(), pc->iu() + 1)});
      };
      auto vol = inner(pc->cell_volume().unsqueeze(0));
      auto total = (inner(corr) * vol).sum({1, 2, 3});
      auto size = (inner(corr).abs() * vol).sum({1, 2, 3});
      for (int n : {IDN, IVX, IVY, IVZ, IPR}) {
        double rel = total[n].item<double>() / size[n].item<double>();
        std::printf(
            "[vic-directions] periodic scheme %d dir %d row %d: sum V corr "
            "= %.3e, relative %.3e\n",
            scheme, dir, n, total[n].item<double>(), rel);
        // every row, both matrices (the partial matrix moves the
        // tangential momenta as donor transfers, conservative too)
        EXPECT_LT(std::abs(rel), 1.e-12)
            << "scheme " << scheme << " dir " << dir << " row " << n;
      }
      EXPECT_TRUE(torch::allclose(corr, du - in));
      EXPECT_FALSE(b->phydro->picorr->status().item<bool>());
    }
  }
}

// Wall (reflecting) line ends: the redistribution closes both ends for mass,
// which the register posts as a face flux; the linearised mirror face carries
// a momentum and energy increment (wall pressure work), so those rows are
// booked as a cell amount (measured here, 1e-2 relative on this random state)
TEST(VicDirections, WallLinesConserveMass) {
  for (int scheme : {1, 9}) {
    for (int dir : {2, 3}) {
      auto b = dir == 2 ? make_block(4, 16, 4, 2, scheme, "[1, 2]", 0., "w")
                        : make_block(4, 4, 16, 3, scheme, "[1, 3]", 0., "w");
      auto c = b->pcoord->options;
      auto [w, du] = random_state({5, c->nc3(), c->nc2(), c->nc1()}, 9);
      auto g = b->phydro->peos->adiabatic_index(w);
      auto corr = b->phydro->picorr->apply_direction(dir, du, w, g, kDt);
      auto pc = b->pcoord;
      using namespace torch::indexing;
      auto inner = [&](torch::Tensor const& t) {
        return t.index({Slice(), Slice(pc->kl(), pc->ku() + 1),
                        Slice(pc->jl(), pc->ju() + 1),
                        Slice(pc->il(), pc->iu() + 1)});
      };
      auto vol = inner(pc->cell_volume().unsqueeze(0));
      auto total = (inner(corr) * vol).sum({1, 2, 3});
      auto size = (inner(corr).abs() * vol).sum({1, 2, 3});
      int normal = dir == 2 ? IVY : IVZ;
      for (int n : {IDN, IVX, IVY, IVZ, IPR}) {
        double rel = total[n].item<double>() / size[n].item<double>();
        std::printf(
            "[vic-directions] wall scheme %d dir %d row %d: relative sum V "
            "corr %.3e%s\n",
            scheme, dir, n, rel, n == normal ? " (normal momentum)" : "");
        if (n == IDN) {
          EXPECT_LT(std::abs(rel), 1.e-12)
              << "scheme " << scheme << " dir " << dir << " row " << n;
        }
      }
    }
  }
}

// The predicated FP64 stage (I-6) along a line: a line whose first stage
// failed is solved again; the others keep their first-stage solution
TEST(VicDirections, Fp64RetrySolvesOnlyFailedLines) {
  auto b = make_block(4, 12, 1, 2, 9, "[1, 2]");
  auto c = b->pcoord->options;
  auto [w, du] = random_state({5, c->nc3(), c->nc2(), c->nc1()}, 7);
  auto g = b->phydro->peos->adiabatic_index(w);
  auto pc = b->pcoord;
  auto icorr = b->phydro->picorr;

  auto clean = du.clone();
  auto reference = du.clone();  // every line solved from the clean input
  icorr->apply_direction(2, reference, w, g, kDt);
  icorr->reset_status();

  // poison one line (x1 index il + 1) in the first stage
  int bad_i = pc->il() + 1;
  auto first = du.clone();
  first[IPR].select(-1, bad_i)[pc->kl()][pc->jl() + 4] =
      std::numeric_limits<double>::quiet_NaN();
  auto poisoned = first.clone();
  icorr->apply_direction(2, first, w, g, kDt);
  auto failed = icorr->stage_failed(2).clone();
  ASSERT_EQ(failed.sum().item<int64_t>(), 1);
  EXPECT_TRUE(failed[pc->kl()][bad_i].item<bool>());
  EXPECT_TRUE(icorr->status().item<bool>());
  // the failed line is undone, bit for bit
  auto cells = icorr->line_mask_to_cells(2, failed).unsqueeze(0);
  EXPECT_TRUE(torch::equal(torch::where(cells, first, 0.).nan_to_num(-1.),
                           torch::where(cells, poisoned, 0.).nan_to_num(-1.)));

  // the FP64 stage, from the clean increment, on the failed line only
  auto second = clean.clone();
  icorr->apply_direction(2, second, w, g, kDt, nullptr, 0., failed);
  auto merged = icorr->merge_fp64(2, failed);
  EXPECT_TRUE(torch::equal(torch::where(cells, second, 0.),
                           torch::where(cells, reference, 0.)));
  // the other lines were left as they came in
  EXPECT_TRUE(torch::equal(torch::where(cells, 0., second),
                           torch::where(cells, 0., clean)));
  // the merged correction: the retry's on the failed line, the first
  // stage's elsewhere, i.e. the clean solve everywhere
  EXPECT_TRUE(torch::allclose(merged, reference - clean, 0., 1.e-12));
  // retried and solved: the step status is clean again
  EXPECT_FALSE(icorr->status().item<bool>());
}

TEST(VicDirections, OptionsAreValidated) {
  EXPECT_NO_THROW(make_block(4, 4, 1, 1, 9, "[1]"));
  EXPECT_NO_THROW(make_block(4, 4, 4, 1, 9, "[1, 2, 3]"));
  EXPECT_THROW(make_block(4, 4, 1, 1, 9, "[2]"), c10::Error);
  EXPECT_THROW(make_block(4, 4, 1, 1, 9, "[1, 1]"), c10::Error);
  EXPECT_THROW(make_block(4, 4, 1, 1, 9, "[1, 3, 2]"), c10::Error);
  EXPECT_THROW(make_block(4, 4, 1, 1, 9, "[1, 4]"), c10::Error);
  // a direction with one cell has no line
  auto b = make_block(4, 4, 1, 1, 9, "[1, 3]");
  EXPECT_THROW(b->phydro->picorr->check_line_extent(3), c10::Error);
  EXPECT_NO_THROW(b->phydro->picorr->check_line_extent(2));
}

// ADI through the hydro step: x1 then x2 lines in one MeshBlock step, on a
// periodic-x2 box at horizontal acoustic Courant ~ 4; the step conserves
// mass and stays finite
TEST(VicDirections, AdiStepConservesMass) {
  auto b = make_block(8, 16, 1, 1, 9, "[1, 2]", -10., "adi");
  auto pc = b->pcoord;
  auto c = pc->options;
  auto w = torch::zeros({5, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
  w[IDN].fill_(1.);
  w[IPR].fill_(1.e5);
  // a horizontal acoustic pulse
  auto x2 = pc->x2v.view({1, -1, 1});
  w[IPR] += 1.e3 * torch::exp(-(x2 - 8.).square() / 4.);
  Variables vars{{"hydro_w", w}};
  b->initialize(vars);
  using namespace torch::indexing;
  auto inner = [&](torch::Tensor const& t) {
    return t.index({Slice(pc->kl(), pc->ku() + 1),
                    Slice(pc->jl(), pc->ju() + 1),
                    Slice(pc->il(), pc->iu() + 1)});
  };
  auto mass = [&]() {
    return (inner(vars.at("hydro_u")[IDN]) * inner(pc->cell_volume()))
        .sum()
        .item<double>();
  };
  double m0 = mass();
  double dt = 0.01;  // c dt / dx2 ~ 3.7
  for (int n = 0; n < 3; ++n) b->forward(vars, dt, n);
  double m1 = mass();
  std::printf("[vic-directions] ADI x1+x2 step: relative mass change %.3e\n",
              (m1 - m0) / m0);
  EXPECT_TRUE(torch::isfinite(vars.at("hydro_u")).all().item<bool>());
  EXPECT_LT(std::abs(m1 - m0) / m0, 1.e-12);
  // the x2 sweep ran in the step and moved the horizontal momentum
  auto c2 = b->phydro->picorr->correction(2);
  ASSERT_TRUE(c2.defined());
  EXPECT_GT(c2[IVY].abs().max().item<double>(), 0.);
  EXPECT_FALSE(b->phydro->picorr->status().item<bool>());
}

// The time step drops the acoustic Courant limit along every direction of
// implicit-directions: dt follows the advective limit there (advection_cfl
// dx / |v|), and the explicit directions keep (|v| + cs). An x1-only deck
// keeps the horizontal acoustic limit.
namespace {
double step_dt(MeshBlock& b, double v2, double v3) {
  auto c = b->pcoord->options;
  auto w = torch::zeros({5, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
  w[IDN].fill_(1.2);
  w[IPR].fill_(1.e5);
  w[IVY].fill_(v2);
  w[IVZ].fill_(v3);
  Variables vars{{"hydro_w", w}};
  b->initialize(vars);
  return b->max_time_step(vars);
}
}  // namespace

TEST(VicDirections, TimeStepFollowsImplicitDirections) {
  double cs = std::sqrt(1.4 * 1.e5 / 1.2), dx = 1., cfl = 0.5;
  // unit cells (make_block): dx = 1 m; v = 10 m/s horizontally
  double acoustic = cfl * dx / (10. + cs);  // the explicit horizontal limit
  double advective = 1.0 * dx / 10.;        // advection_cfl dx / |v|
  for (auto [dirs, nx3] : {std::pair<char const*, int>{"[1]", 1},
                           {"[1, 2]", 1},
                           {"[1, 2, 3]", 8},
                           {"[1, 3]", 8}}) {
    auto b = make_block(16, 32, nx3, 1, 9, dirs, 0., "dt");
    double dt = step_dt(b, 10., nx3 > 1 ? 10. : 0.);
    std::string d = dirs;
    bool x2 = d.find('2') != std::string::npos;
    bool x3 = d.find('3') != std::string::npos;
    // the limit: the explicit horizontal directions' acoustic one, else the
    // implicit ones' advective one
    bool explicit_h = !x2 || (nx3 > 1 && !x3);
    double expect = explicit_h ? acoustic : advective;
    std::printf(
        "[vic-directions] dt with implicit-directions %s (nx3 %d): %.6e "
        "(acoustic %.6e, advective %.6e)\n",
        dirs, nx3, dt, acoustic, advective);
    EXPECT_NEAR(dt, expect, 1.e-12 * expect) << dirs;
  }
}
