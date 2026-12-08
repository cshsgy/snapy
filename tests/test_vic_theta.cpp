// The theta-weighted VIC correction (integration/implicit-theta for the x2,
// x3 lines, default 0.55; implicit-theta-x1 for the vertical one, default 1).
// Each RK3 stage solves (I + theta w2 dt J) x = du (w2 the stage weight).
// The options are read and checked; theta = 1 is the correction as before,
// bit for bit; theta reaches the solve; and a periodic linear acoustic wave
// at horizontal acoustic Courant 5 stays bounded with theta = 0.55.

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <snap/implicit/implicit_hydro.hpp>
#include <snap/mesh/meshblock.hpp>

using namespace snap;

namespace {

constexpr double kGamma = 1.4, kRho = 1.2, kPres = 1.e5;

//! a Cartesian dry box, dx = 100 m: reflecting x1, periodic x2, x3
MeshBlock make_block(int nx1, int nx2, std::string const& dirs,
                     std::string const& theta_keys, std::string const& tag) {
  std::string card = R"(
geometry:
  type: cartesian
  cells: {nx1: )" + std::to_string(nx1) +
                     ", nx2: " + std::to_string(nx2) + R"(, nx3: 1, nghost: 3}
  bounds: {x1min: 0, x1max: )" +
                     std::to_string(100 * nx1) +
                     ", x2min: 0, x2max: " + std::to_string(100 * nx2) +
                     R"(, x3min: 0, x3max: 100}
dynamics:
  equation-of-state: {type: ideal-gas, gammad: 1.4, weight: 0.029}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: lmars}
forcing:
  const-gravity: {grav1: 0.}
integration: {type: rk3, implicit-scheme: 9, implicit-directions: )" +
                     dirs + theta_keys + R"(, cfl: 0.5}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting,
             x2-inner: periodic, x2-outer: periodic,
             x3-inner: periodic, x3-outer: periodic}
)";
  auto path = "test-vic-theta-" + tag + ".yaml";
  {
    std::ofstream f(path);
    f << card;
  }
  auto opts = MeshBlockOptionsImpl::from_yaml(path);
  std::remove(path.c_str());
  return MeshBlock(opts);
}

//! a uniform state at rest plus a small x2 acoustic wave (pressure and the
//! matching x2 velocity of a right-going wave), or a uniform state with a
//! small vertical bump when vertical is set
Variables init(MeshBlock& b, double amp, bool vertical = false) {
  auto pc = b->pcoord;
  auto c = pc->options;
  auto w = torch::zeros({5, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
  double cs = std::sqrt(kGamma * kPres / kRho);
  double L = 100. * c->nx2();
  auto x2 = pc->x2v.view({1, -1, 1});
  auto x1 = pc->x1v.view({1, 1, -1});
  auto shape = vertical ? torch::exp(-(x1 - 200.).square() / 1.e4) + 0. * x2
                        : torch::sin(2. * M_PI * 4. * x2 / L) + 0. * x1;
  w[IDN] = kRho * (1. + amp * shape);
  w[IPR] = kPres * (1. + kGamma * amp * shape);
  if (!vertical) w[IVY] = cs * amp * shape;
  Variables vars{{"hydro_w", w}};
  b->initialize(vars);
  return vars;
}

void step(MeshBlock& b, Variables& vars, double dt) {
  for (int s = 0; s < static_cast<int>(b->pintg->stages.size()); ++s)
    b->forward(vars, dt, s);
}

//! the acoustic energy of the perturbation about the uniform state, from
//! the conserved state: p'^2 / (gamma p) + rho |v|^2, interior sum
double acoustic_energy(MeshBlock& b, Variables& vars) {
  auto pc = b->pcoord;
  using namespace torch::indexing;
  auto in = [&](torch::Tensor const& t) {
    return t.index({Slice(pc->kl(), pc->ku() + 1),
                    Slice(pc->jl(), pc->ju() + 1),
                    Slice(pc->il(), pc->iu() + 1)});
  };
  auto u = vars.at("hydro_u");
  auto rho = in(u[IDN]);
  auto m2 = (in(u[IVX]).square() + in(u[IVY]).square() + in(u[IVZ]).square());
  auto p = (kGamma - 1.) * (in(u[IPR]) - 0.5 * m2 / rho);
  return ((p - kPres).square() / (kGamma * kPres) + m2 / rho)
      .sum()
      .item<double>();
}

double c5_dt() { return 5. * 100. / std::sqrt(kGamma * kPres / kRho); }

}  // namespace

TEST(VicTheta, OptionsAreReadWithDefaults) {
  auto d = make_block(4, 8, "[1, 2]", "", "d");
  EXPECT_DOUBLE_EQ(d->phydro->picorr->options->theta(), 0.55);
  EXPECT_DOUBLE_EQ(d->phydro->picorr->options->theta_x1(), 1.0);
  auto b = make_block(4, 8, "[1, 2]",
                      ", implicit-theta: 0.6, implicit-theta-x1: 0.9", "s");
  EXPECT_DOUBLE_EQ(b->phydro->picorr->options->theta(), 0.6);
  EXPECT_DOUBLE_EQ(b->phydro->picorr->options->theta_x1(), 0.9);
  EXPECT_THROW(make_block(4, 8, "[1, 2]", ", implicit-theta: 0", "z"),
               c10::Error);
  EXPECT_THROW(make_block(4, 8, "[1, 2]", ", implicit-theta-x1: 1.5", "h"),
               c10::Error);
}

// theta-x1 = 1 (the default) is the vertical correction as it was: an
// explicit implicit-theta-x1: 1 and an x1-only deck with any horizontal
// theta step bit for bit like the default deck
TEST(VicTheta, ThetaOneIsTheCorrectionAsBefore) {
  auto a = make_block(16, 8, "[1]", "", "a");
  auto b = make_block(16, 8, "[1]",
                      ", implicit-theta-x1: 1, implicit-theta: 0.7", "b");
  auto va = init(a, 1.e-3, true), vb = init(b, 1.e-3, true);
  double dt = 0.5;  // vertical acoustic Courant ~ 1.7
  for (int n = 0; n < 3; ++n) {
    step(a, va, dt);
    step(b, vb, dt);
  }
  EXPECT_TRUE(torch::equal(va.at("hydro_u"), vb.at("hydro_u")));
}

// theta reaches each stage's x2 solve: theta 0.55 and 1 differ, and theta 1
// for x2 equals an explicitly written 1
TEST(VicTheta, ThetaReachesTheHorizontalSolve) {
  auto a = make_block(4, 32, "[1, 2]", ", implicit-theta: 1", "t1");
  auto b = make_block(4, 32, "[1, 2]", ", implicit-theta: 0.55", "t055");
  auto va = init(a, 1.e-3), vb = init(b, 1.e-3);
  step(a, va, c5_dt());
  step(b, vb, c5_dt());
  auto diff = (va.at("hydro_u") - vb.at("hydro_u")).abs().max().item<double>();
  std::printf("[vic-theta] one C=5 step, theta 1 vs 0.55: max |du| %.3e\n",
              diff);
  EXPECT_GT(diff, 0.);
}

// (b)'s per-stage placement: a linear periodic acoustic wave at horizontal
// acoustic Courant 5, RK3 with the x2 correction in every stage, theta 0.55:
// the acoustic energy never exceeds its initial value (100 steps); theta 1
// damps it more
TEST(VicTheta, PeriodicAcousticAtC5Bounded) {
  double end055 = 0., end100 = 0.;
  for (double theta : {0.55, 1.0}) {
    auto b = make_block(4, 32, "[1, 2]",
                        ", implicit-theta: " + std::to_string(theta),
                        "c5" + std::to_string(int(100 * theta)));
    auto vars = init(b, 1.e-4);
    double e0 = acoustic_energy(b, vars), emax = e0, e = e0, e5 = 0.;
    for (int n = 0; n < 100; ++n) {
      step(b, vars, c5_dt());
      ASSERT_TRUE(torch::isfinite(vars.at("hydro_u")).all().item<bool>())
          << "theta " << theta << " step " << n;
      e = acoustic_energy(b, vars);
      emax = std::max(emax, e);
      if (n == 4) e5 = e;
    }
    std::printf(
        "[vic-theta] C=5, theta %.2f, 100 RK3 steps: E_max/E0 = %.6f, "
        "E(5 steps)/E0 = %.6e, E_end/E0 = %.3e\n",
        theta, emax / e0, e5 / e0, e / e0);
    EXPECT_LE(emax, e0 * (1. + 1.e-6)) << "theta " << theta;
    (theta == 1.0 ? end100 : end055) = e5 / e0;
  }
  // backward Euler (theta 1) damps the wave more than theta 0.55 (after 5
  // steps; by 100 both are at round-off)
  EXPECT_LT(end100, end055);
}
