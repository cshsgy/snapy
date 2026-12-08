// m6 opt-in subcycling in the registered chemistry slot (the last op of the
// last RK stage, MeshBlockImpl::stage_chemistry):
// (i)   chemistry/dt_max > 0: the chemistry step runs n = ceil(dt/dt_max -
//       1e-12) times at dt/n instead of once at dt. Checked bitwise against
//       the same block without a registered step, followed by n explicit
//       ChemistrySource::forward(dt/n) calls; n = 5 at dt = 2.881844380403458,
//       dt_max = 0.6484149855907781 (dt/n = 0.5763688760806917), and the
//       result differs from 4 or 6 substeps;
// (ii)  the default (no key, dt_max 0) is one call at dt, bitwise;
// (iii) sedimentation/subcycle: true (needs split: true) interleaves
//       n x (apply_sedimentation(u, dt/n); chemistry forward(dt/n)) in that
//       slot, bitwise against the same sequence run by hand after the step,
//       and differs from n sedimentation substeps followed by n chemistry
//       substeps;
// (iv)  subcycle without split, and a negative dt_max, are refused with a
//       message naming the key.

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <kintera/kinetics/kinetics.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <snap/chemistry/chemistry_source.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>
#include <string>

using namespace snap;

namespace {

constexpr double kDt = 2.881844380403458;       // C = 4 in the m4 deck
constexpr double kDtMax = 0.6484149855907781;   // C = 0.9 (the reference dt)

constexpr char const* kX1 = "implicit-scheme: 9, implicit-directions: [1]";
constexpr char const* kX12 =
    "implicit-scheme: 9, implicit-directions: [1, 2], implicit-theta: 0.55";

std::string card(std::string const& sed_extra, std::string const& top_extra,
                 std::string const& implicit = kX1) {
  return R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - name: dry
    composition: {O: 0.42, N: 1.56, Ar: 0.01}
    cv_R: 2.5
  - name: H2O
    composition: {H: 2, O: 1}
    cv_R: 2.5
    u0_R: 0.
  - name: H2O(l)
    composition: {H: 2, O: 1}
    cv_R: 9.0
    u0_R: -3430.
  - name: H2O(l,p)
    composition: {H: 2, O: 1}
    cv_R: 9.0
    u0_R: -3430.
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 1600., x2min: 0., x2max: 3200., x3min: -0.5, x3max: 0.5}
  cells: {nx1: 16, nx2: 4, nx3: 1, nghost: 3}
dynamics:
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: lmars}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic,
             x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
integration: {type: rk3, cfl: 0.9, )" + implicit + R"(, nlim: -1, tlim: 1.e9}
forcing:
  const-gravity: {grav1: -9.8}
sedimentation:
  radius:
    H2O(l,p): 1.0e-10
  density:
    H2O(l,p): 1000.
  const-vsed:
    H2O(l,p): -10.0)" +
         sed_extra + R"(
reactions:
  - equation: H2O <=> H2O(l)
    type: nucleation
    rate-constant: {formula: h2o_ideal}
  - equation: H2O(l) => H2O(l,p)
    type: coagulation
    rate-constant: {A: 0.1, b: 0, Ea_R: 0.}
  - equation: H2O(l,p) => H2O
    type: evaporation
    rate-constant: {formula: h2o_ideal, diff_c: 0.2e-4, diff_T: 1.75, diff_P: -1., vm: 18.e-6, diameter: 1.e-4}
)" + top_extra;
}

std::string write(std::string const& text, std::string const& tag) {
  auto path = "test-m6-subcycle-" + tag + ".yaml";
  std::ofstream f(path);
  f << text;
  return path;
}

//! a block from the deck; with `chem` the deck's reactions are registered as
//! the block's chemistry step
MeshBlock make_block(std::string const& sed_extra, std::string const& top_extra,
                     bool chem, std::string const& tag,
                     std::string const& implicit = kX1) {
  auto path = write(card(sed_extra, top_extra, implicit), tag);
  MeshBlock b = nullptr;
  try {
    b = MeshBlock(MeshBlockOptionsImpl::from_yaml(path));
    if (chem) b->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(path));
  } catch (...) {
    std::remove(path.c_str());
    throw;
  }
  std::remove(path.c_str());
  return b;
}

//! a standalone chemistry step built from the same reactions
std::shared_ptr<ChemistrySource> make_chem(MeshBlock& b) {
  auto path = write(card("", ""), "chem");
  auto k = kintera::KineticsOptionsImpl::from_yaml(path);
  std::remove(path.c_str());
  return std::make_shared<ChemistrySource>(*k, b->thermo()->options);
}

//! the message of the error from_yaml raises for `text`, or "" if none
std::string from_yaml_error(std::string const& text, std::string const& tag) {
  auto path = write(text, tag);
  std::string msg;
  try {
    MeshBlockOptionsImpl::from_yaml(path);
  } catch (std::exception const& e) {
    msg = e.what();
  }
  std::remove(path.c_str());
  return msg;
}

//! a subsaturated column at rest carrying rain in its upper half: the rain
//! evaporates (the chemistry step is nonlinear in dt) and settles
Variables init(MeshBlock& b) {
  auto pc = b->pcoord;
  auto peos = b->phydro->peos;
  auto c = pc->options;
  int nvar = peos->nvar();
  auto w = torch::zeros({nvar, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
  auto z = pc->x1v.view({1, 1, -1});
  auto x = pc->x2v.view({1, -1, 1});
  w[IPR] = 1.e5 * torch::exp(-z / 8000.) + 0. * x;
  w[IDN] = 1.16 * torch::exp(-z / 8000.) + 0. * x;
  w[ICY + 0] = 1.e-3;
  w[ICY + 2] = torch::where(z > 800., 2.e-3, 0.) *
               (1. + 0.1 * torch::sin(2. * M_PI * x / 3200.));
  Variables vars{{"hydro_w", w}};
  b->initialize(vars);
  return vars;
}

void step(MeshBlock& b, Variables& v, double dt) {
  for (int s = 0; s < 3; ++s) b->forward(v, dt, s);
}

torch::Tensor interior(MeshBlock& b, Variables const& v) {
  return v.at("hydro_u").index(b->part({0, 0, 0}, PartOptions().exterior(false)));
}

//! one step of a block without a registered chemistry step, then n explicit
//! chemistry substeps of dt/n
torch::Tensor by_hand_chem(int n) {
  auto b = make_block("", "", false, "hand" + std::to_string(n));
  auto chem = make_chem(b);
  auto v = init(b);
  step(b, v, kDt);
  for (int k = 0; k < n; ++k) chem->forward(*b, v, kDt / n);
  return interior(b, v).clone();
}

}  // namespace

// (i) n = ceil(dt/dt_max - 1e-12) substeps of dt/n
TEST(M6Subcycle, ChemDtMaxRunsFiveSubstepsOfDtOverFive) {
  int n = static_cast<int>(std::ceil(kDt / kDtMax - 1.e-12));
  ASSERT_EQ(n, 5);
  EXPECT_EQ(kDt / n, 0.5763688760806917);
  auto b = make_block("", "chemistry: {dt_max: 0.6484149855907781}\n", true,
                      "dtmax");
  auto v = init(b);
  step(b, v, kDt);
  auto got = interior(b, v);
  auto five = by_hand_chem(5);
  EXPECT_TRUE(torch::equal(got, five))
      << "max |diff| vs 5 substeps "
      << (got - five).abs().max().item<double>();
  EXPECT_FALSE(torch::equal(got, by_hand_chem(4)));
  EXPECT_FALSE(torch::equal(got, by_hand_chem(6)));
  EXPECT_FALSE(torch::equal(got, by_hand_chem(1)));
}

// (ii) the default: one chemistry call at dt
TEST(M6Subcycle, DefaultIsOneCallAtDt) {
  auto b = make_block("", "", true, "default");
  auto v = init(b);
  step(b, v, kDt);
  EXPECT_TRUE(torch::equal(interior(b, v), by_hand_chem(1)));
}

// (iii) the interleave: n x (sedimentation dt/n; chemistry dt/n)
TEST(M6Subcycle, SedSubcycleInterleavesSedThenChem) {
  auto a = make_block("\n  split: true\n  subcycle: true",
                      "chemistry: {dt_max: 0.6484149855907781}\n", true,
                      "sub");
  auto va = init(a);
  step(a, va, kDt);
  auto got = interior(a, va).clone();

  // by hand: split dynamics, then the sequence after the step
  auto hand = [](bool interleave) {
    auto b = make_block("\n  split: true", "", false,
                        interleave ? "hand-il" : "hand-blk");
    auto chem = make_chem(b);
    auto v = init(b);
    step(b, v, kDt);
    int n = 5;
    double h = kDt / n;
    if (interleave) {
      for (int k = 0; k < n; ++k) {
        b->phydro->apply_sedimentation(v.at("hydro_u"), h);
        chem->forward(*b, v, h);
      }
    } else {
      for (int k = 0; k < n; ++k)
        b->phydro->apply_sedimentation(v.at("hydro_u"), h);
      for (int k = 0; k < n; ++k) chem->forward(*b, v, h);
    }
    return interior(b, v).clone();
  };
  auto il = hand(true);
  EXPECT_TRUE(torch::equal(got, il))
      << "max |diff| vs interleaved " << (got - il).abs().max().item<double>();
  EXPECT_FALSE(torch::equal(got, hand(false)));
}

// (iv) subcycle needs split; dt_max must be >= 0
TEST(M6Subcycle, SubcycleWithoutSplitIsRefused) {
  for (auto extra : {std::string("\n  subcycle: true"),
                     std::string("\n  split: false\n  subcycle: true")}) {
    auto msg = from_yaml_error(card(extra, ""), "nosplit");
    EXPECT_NE(msg.find("sedimentation/subcycle needs sedimentation/split: true"),
              std::string::npos)
        << "got: " << msg;
  }
}

TEST(M6Subcycle, NegativeDtMaxIsRefused) {
  auto msg = from_yaml_error(card("", "chemistry: {dt_max: -1.0}\n"), "neg");
  EXPECT_NE(msg.find("chemistry/dt_max"), std::string::npos) << "got: " << msg;
}

// ---------------------------------------------------------------------------
// x1 + x2 implicit (implicit-directions [1, 2], implicit-theta 0.55), split
// and sedimentation/subcycle (Xi, m6 item 6). In subcycle mode each substep's
// apply_sedimentation(u, dt/n) passes its increment through the implicit
// correction with dt/n as the operator dt, so the x1 column uses dt/n and the
// x2 lines theta * dt/n (hydro_forward.cpp:472-477 -> hydro.cpp:469-541).
namespace {

//! interior total mass: dry density plus every species row, times volume
double total_mass(MeshBlock& b, Variables const& v) {
  auto pc = b->pcoord;
  using namespace torch::indexing;
  auto in = [&](torch::Tensor const& t) {
    return t.index({Slice(pc->kl(), pc->ku() + 1), Slice(pc->jl(), pc->ju() + 1),
                    Slice(pc->il(), pc->iu() + 1)});
  };
  auto u = v.at("hydro_u");
  int ny = u.size(0) - ICY;
  auto rho = u[IDN] + u.narrow(0, ICY, ny).sum(0);
  return (in(rho) * in(pc->cell_volume())).sum().item<double>();
}

//! the split [1, 2] block stepped once, then by hand n x (settling dt/n;
//! chemistry dt/n): the non-subcycled split path at n = 1
torch::Tensor by_hand_x12(int n) {
  auto b = make_block("\n  split: true", "", false, "x12hand" + std::to_string(n),
                      kX12);
  auto chem = make_chem(b);
  auto v = init(b);
  step(b, v, kDt);
  double h = kDt / n;
  for (int k = 0; k < n; ++k) {
    b->phydro->apply_sedimentation(v.at("hydro_u"), h);
    chem->forward(*b, v, h);
  }
  return interior(b, v).clone();
}

}  // namespace

// (a) n = 1: subcycle equals the non-subcycled split path (settling dt, then
// chemistry dt, after the step), bitwise: the same calls on the same state
TEST(M6SubcycleX12, OneSubstepEqualsSplitPath) {
  auto a = make_block("\n  split: true\n  subcycle: true", "", true, "x12n1",
                      kX12);
  auto v = init(a);
  step(a, v, kDt);
  auto got = interior(a, v);
  auto ref = by_hand_x12(1);
  EXPECT_TRUE(torch::equal(got, ref))
      << "max |diff| " << (got - ref).abs().max().item<double>();
}

// (b) n = 5 via chemistry/dt_max: bitwise against 5 x (settling dt/5;
// chemistry dt/5) by hand; then three steps with no redo cause, a finite
// state, and the interior total mass conserved to 1e-12 (the split clamp
// test's bound: walls reflect, x2 is periodic, no sink)
TEST(M6SubcycleX12, FiveSubstepsMatchByHandAndConserveMass) {
  auto a = make_block("\n  split: true\n  subcycle: true",
                      "chemistry: {dt_max: 0.6484149855907781}\n", true,
                      "x12n5", kX12);
  ASSERT_EQ(a->chemistry_substeps(kDt), 5);
  auto v = init(a);
  double m0 = total_mass(a, v);
  step(a, v, kDt);
  auto got = interior(a, v).clone();
  auto ref = by_hand_x12(5);
  EXPECT_TRUE(torch::equal(got, ref))
      << "max |diff| " << (got - ref).abs().max().item<double>();
  EXPECT_FALSE(torch::equal(got, by_hand_x12(1)));
  for (int s = 0; s < 3; ++s) {
    if (s > 0) step(a, v, kDt);
    EXPECT_EQ(a->check_redo(v), 0) << "step " << s;
    EXPECT_TRUE(torch::isfinite(v.at("hydro_u")).all().item<bool>())
        << "step " << s;
    double m = total_mass(a, v);
    std::printf("[m6-x12] n=5 step %d: total mass rel. change %.3e\n", s,
                (m - m0) / m0);
    EXPECT_LT(std::abs(m - m0) / m0, 1.e-12) << "step " << s;
  }
}

// (c) the x2 lines act inside a substep, theta-weighted, at the substep dt:
// one apply_sedimentation(u, dt/5) from the same state differs between
// [1, 2] (theta 0.55), [1, 2] (theta 1) and [1]; and the library's substeps
// are bitwise those dt/5 calls (test (b)). The operator dt inside one call
// is not separately observable through the public API (the flux and the
// correction share it)
TEST(M6SubcycleX12, X2LinesActInsideASubstepWithTheta) {
  double h = kDt / 5;
  auto one = [&](std::string const& implicit, std::string const& tag) {
    auto b = make_block("\n  split: true", "", false, tag, implicit);
    auto v = init(b);
    auto u = v.at("hydro_u").clone();
    auto du = b->phydro->apply_sedimentation(u, h);
    return interior(b, Variables{{"hydro_u", du}}).clone();
  };
  auto d055 = one(kX12, "x2t055");
  auto d1 = one("implicit-scheme: 9, implicit-directions: [1, 2], "
                "implicit-theta: 1.0",
                "x2t1");
  auto dx1 = one(kX1, "x2off");
  ASSERT_GT(d055.abs().max().item<double>(), 0.) << "nothing settled";
  double s = d055.abs().max().item<double>();
  std::printf("[m6-x12] substep dt/5: max |d(theta .55) - d(x1 only)| / max "
              "|d| = %.3e, max |d(theta .55) - d(theta 1)| / max |d| = %.3e\n",
              (d055 - dx1).abs().max().item<double>() / s,
              (d055 - d1).abs().max().item<double>() / s);
  EXPECT_FALSE(torch::equal(d055, dx1)) << "the x2 lines did not act";
  EXPECT_FALSE(torch::equal(d055, d1)) << "theta did not enter the x2 lines";
}
