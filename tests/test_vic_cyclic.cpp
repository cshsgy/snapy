// Periodic x2 / x3 VIC lines held in one block: the cyclic block-tridiagonal
// solve (block Thomas plus a rank-N block Woodbury correction for the corner
// coupling). The one-step amplification of the linearised 1-D scheme on a
// uniform state is bounded at C = 0.5 ... 10 and matches the single-block
// cyclic reference (backward Euler with the first-order Roe operator).

#include <gtest/gtest.h>
#include <torch/torch.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <snap/implicit/implicit_hydro.hpp>
#include <snap/mesh/meshblock.hpp>

using namespace snap;

namespace {

constexpr double kGamma = 1.4, kRho = 1., kPres = 1.e5;

//! a Cartesian block, unit spacing, periodic along every direction except
//! x1 (reflecting), const gravity 0
MeshBlock periodic_block(int nx1, int nx2, int nx3, int scheme,
                         std::string const& dirs, std::string const& tag) {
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
  const-gravity: {grav1: 0.}
integration: {type: rk3, implicit-scheme: )" +
      std::to_string(scheme) + ", implicit-directions: " + dirs + R"(, cfl: 0.5}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting,
             x2-inner: periodic, x2-outer: periodic,
             x3-inner: periodic, x3-outer: periodic}
)";
  auto path = "test-vic-cyclic-" + tag + ".yaml";
  {
    std::ofstream f(path);
    f << card;
  }
  auto opts = MeshBlockOptionsImpl::from_yaml(path);
  std::remove(path.c_str());
  return MeshBlock(opts);
}

//! the 1-D Euler flux of the conserved state q = (rho, m_n, m_t1, m_t2, E)
torch::Tensor euler_flux(torch::Tensor const& q) {
  auto rho = q[0], u = q[1] / rho;
  auto ke = 0.5 * (q[1].square() + q[2].square() + q[3].square()) / rho;
  auto p = (kGamma - 1.) * (q[4] - ke);
  return torch::stack({q[1], q[1] * u + p, q[2] * u, q[3] * u, (q[4] + p) * u});
}

//! the flux Jacobian A and the Roe dissipation |A| of the uniform state q0
//! (a uniform state's Roe average is the state itself), by forward-mode
//! differences in FP64 complex step-free central differences of the flux
std::pair<torch::Tensor, torch::Tensor> jacobians(torch::Tensor const& q0) {
  auto A = torch::zeros({5, 5}, torch::kFloat64);
  for (int k = 0; k < 5; ++k) {
    double h = 1.e-6 * std::max(1., std::abs(q0[k].item<double>()));
    auto qp = q0.clone(), qm = q0.clone();
    qp[k] += h;
    qm[k] -= h;
    A.select(1, k).copy_((euler_flux(qp) - euler_flux(qm)) / (2. * h));
  }
  auto [ev, R] = torch::linalg_eig(A);
  auto absA = torch::real(
      torch::matmul(torch::matmul(R, torch::diag(torch::abs(ev)).to(R.dtype())),
                    torch::linalg_inv(R)));
  return {A, absA};
}

struct Amplification {
  double radius_code = 0., radius_ref = 0., max_diff = 0.;
};

//! the one-step map u -> u + S(E u) on one periodic line of n cells along
//! x_dir: E the forward-Euler increment of the first-order Roe flux (the
//! reference's explicit operator), S the code's VIC line correction. Columns
//! of the block are identical; one is read. The reference is the
//! single-block cyclic one, M = (I + dt J)^{-1}, J the same Roe operator.
Amplification amplification(int dir, int scheme, double C, int n) {
  auto b = dir == 2 ? periodic_block(4, n, 1, scheme, "[1, 2]", "a2")
                    : periodic_block(4, 4, n, scheme, "[1, 3]", "a3");
  auto pc = b->pcoord;
  auto c = pc->options;
  double cs = std::sqrt(kGamma * kPres / kRho);
  double un = 0.1 * cs;  // Mach 0.1 along the line
  double dt = C / (un + cs);
  int vn = dir == 2 ? IVY : IVZ;  // the line-normal velocity row

  auto w = torch::zeros({5, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
  w[IDN].fill_(kRho);
  w[IPR].fill_(kPres);
  w[vn].fill_(un);
  auto gamma = b->phydro->peos->adiabatic_index(w);

  // line state, conserved, in the line frame (rho, m_n, m_t1, m_t2, E)
  auto q0 = torch::tensor(
      {kRho, kRho * un, 0., 0., kPres / (kGamma - 1.) + 0.5 * kRho * un * un},
      torch::kFloat64);
  auto [A, absA] = jacobians(q0);
  // global row of line-frame row r: rho, m_n, m_t1, m_t2, E
  std::array<int, 5> grow = dir == 2
                                ? std::array<int, 5>{IDN, IVY, IVZ, IVX, IPR}
                                : std::array<int, 5>{IDN, IVZ, IVX, IVY, IPR};
  int nn = 5 * n;
  // E: dt L u_i = -dt [F_{i+1/2} - F_{i-1/2}], F = A (ul+ur)/2 - |A|(ur-ul)/2
  auto Ap = 0.5 * (A + absA), Am = 0.5 * (A - absA);
  auto E = torch::zeros({nn, nn}, torch::kFloat64);
  auto J = torch::zeros({nn, nn}, torch::kFloat64);  // dt J (implicit)
  for (int i = 0; i < n; ++i) {
    int im = (i + n - 1) % n, ip = (i + 1) % n;
    auto blk = [&](torch::Tensor& M, int r, int s, torch::Tensor const& v) {
      M.slice(0, 5 * r, 5 * r + 5).slice(1, 5 * s, 5 * s + 5) += v;
    };
    // F_{i+1/2} = Ap u_i + Am u_{i+1}; F_{i-1/2} = Ap u_{i-1} + Am u_i
    blk(E, i, i, -dt * (Ap - Am));
    blk(E, i, ip, -dt * Am);
    blk(E, i, im, dt * Ap);
    blk(J, i, i, dt * (Ap - Am));
    blk(J, i, ip, dt * Am);
    blk(J, i, im, -dt * Ap);
  }
  auto Mref = torch::linalg_inv(torch::eye(nn, torch::kFloat64) + J);

  // the code's map, column by column: e_k scaled per row
  std::array<double, 5> scale = {1.e-6 * kRho, 1.e-6 * kRho * cs,
                                 1.e-6 * kRho * cs, 1.e-6 * kRho * cs,
                                 1.e-6 * kPres};
  using namespace torch::indexing;
  int ks = pc->kl(), js = pc->jl(), is = pc->il();
  auto at = [&](torch::Tensor const& t, int row, int cell) {
    return dir == 2 ? t[row][ks][js + cell][is] : t[row][ks + cell][js][is];
  };
  auto M = torch::zeros({nn, nn}, torch::kFloat64);
  auto icorr = b->phydro->picorr;
  for (int col = 0; col < nn; ++col) {
    auto u = torch::zeros({nn}, torch::kFloat64);
    u[col] = scale[col % 5];
    auto e = torch::matmul(E, u);  // explicit increment, line frame
    auto du = torch::zeros_like(w);
    for (int cell = 0; cell < n; ++cell)
      for (int r = 0; r < 5; ++r) {
        // every column of the block carries the same line
        auto plane = dir == 2 ? du[grow[r]].select(1, js + cell)
                              : du[grow[r]].select(0, ks + cell);
        plane.fill_(e[5 * cell + r].item<double>());
      }
    icorr->apply_direction(dir, du, w, gamma, dt);
    auto out = u.clone();
    for (int cell = 0; cell < n; ++cell)
      for (int r = 0; r < 5; ++r) out[5 * cell + r] += at(du, grow[r], cell);
    M.select(1, col).copy_(out / scale[col % 5]);
  }
  // compare in the same row scaling
  auto S =
      torch::diag(torch::tensor(std::vector<double>(scale.begin(), scale.end()),
                                torch::kFloat64)
                      .repeat({n}));
  auto Sinv = torch::linalg_inv(S);
  auto Mref_s = torch::matmul(Sinv, torch::matmul(Mref, S));
  auto M_s = torch::matmul(Sinv, torch::matmul(M, S));
  Amplification res;
  res.radius_code = torch::abs(torch::linalg_eigvals(M_s)).max().item<double>();
  res.radius_ref =
      torch::abs(torch::linalg_eigvals(Mref_s)).max().item<double>();
  res.max_diff = (M_s - Mref_s).abs().max().item<double>();
  return res;
}

}  // namespace

// (ii) the one-step amplification on a uniform state: bounded at every C,
// and for the full matrix equal to the single-block cyclic reference
TEST(VicCyclic, AmplificationBoundedAndMatchesCyclicReference) {
  for (int scheme : {9, 1}) {
    for (int dir : {2, 3}) {
      for (double C : {0.5, 1., 2., 5., 10.}) {
        auto r = amplification(dir, scheme, C, 24);
        std::printf(
            "[vic-cyclic] scheme %d dir %d C %4.1f: spectral radius code "
            "%.15f reference %.15f max |M - Mref| %.3e\n",
            scheme, dir, C, r.radius_code, r.radius_ref, r.max_diff);
        EXPECT_LE(r.radius_code, 1. + 1.e-10)
            << "scheme " << scheme << " dir " << dir << " C " << C;
        // the full matrix is the reference operator; the partial one keeps
        // the tangential momenta explicit, so only its bound is checked
        if (scheme == 9) {
          EXPECT_LT(r.max_diff, 1.e-9)
              << "scheme " << scheme << " dir " << dir << " C " << C;
        }
      }
    }
  }
}

namespace {

//! (i): the cyclic solve against a dense solve of the same periodic block
//! system. Returns {max |x - x_dense| / max |x_dense|, max |A x - r| / max
//! |r|} over every line of the block
std::pair<double, double> dense_check(int dir, int scheme) {
  int n = 12;
  auto b = dir == 2 ? periodic_block(4, n, 4, scheme, "[1, 2]", "d2")
                    : periodic_block(4, 4, n, scheme, "[1, 3]", "d3");
  auto c = b->pcoord->options;
  torch::manual_seed(3 + scheme + dir);
  auto o = torch::TensorOptions().dtype(torch::kFloat64);
  auto shape = std::vector<int64_t>{5, c->nc3(), c->nc2(), c->nc1()};
  auto w = torch::zeros(shape, o);
  w[IDN] = 1. + 0.1 * torch::rand(w[IDN].sizes(), o);
  w.narrow(0, IVX, 3) = 30. * torch::randn(w.narrow(0, IVX, 3).sizes(), o);
  w[IPR] = 1.e5 * (1. + 0.1 * torch::rand(w[IPR].sizes(), o));
  // the ghosts hold the periodic images, as after a boundary exchange; the
  // operator fills its line copies' ghosts itself, so any values do here
  auto du = torch::zeros(shape, o);
  du[IDN] = 1.e-3 * torch::randn(du[IDN].sizes(), o);
  du.narrow(0, IVX, 3) = 0.1 * torch::randn(du.narrow(0, IVX, 3).sizes(), o);
  du[IPR] = 1.e2 * torch::randn(du[IPR].sizes(), o);
  auto g = b->phydro->peos->adiabatic_index(w);
  double dt = 0.02;  // acoustic C ~ 8
  auto icorr = b->phydro->picorr;
  auto sys = icorr->line_system(dir, du, w, g, dt);
  int m = scheme == 9 ? 5 : 3;
  auto du_in = du.clone();
  icorr->apply_direction(dir, du, w, g, dt);
  auto x = icorr->line_solution(dir);

  // the right-hand side, line frame: rho, m_n, [m_t1, m_t2,] E over dt
  auto pc = b->pcoord;
  std::array<int, 5> grow = dir == 2
                                ? std::array<int, 5>{IDN, IVY, IVZ, IVX, IPR}
                                : std::array<int, 5>{IDN, IVZ, IVX, IVY, IPR};
  std::vector<int> rows =
      m == 5 ? std::vector<int>{0, 1, 2, 3, 4} : std::vector<int>{0, 1, 4};
  using namespace torch::indexing;
  // the line layout of du: dir 2 [nvar, k, i, j], dir 3 [nvar, j, i, k]
  auto line =
      dir == 2 ? du_in.permute({0, 1, 3, 2}) : du_in.permute({0, 2, 3, 1});
  int ol = dir == 2 ? pc->kl() : pc->jl(), ou = dir == 2 ? pc->ku() : pc->ju();
  int ll = dir == 2 ? pc->jl() : pc->kl();
  auto in = line.index({Slice(), Slice(ol, ou + 1),
                        Slice(pc->il(), pc->iu() + 1), Slice(ll, ll + n)});
  int no = in.size(1), nm = in.size(2);
  std::vector<torch::Tensor> rr;
  for (int r : rows) rr.push_back(in[grow[r]] / dt);
  auto rhs = torch::stack(rr, -1);  // [no, nm, n, m]
  if (m == 3) rhs = rhs - sys[3].view({no, nm, n, m});

  auto blocks = [&](torch::Tensor const& t) {  // [no, nm, n, row, col]
    return t.view({no, nm, n, m, m}).transpose(-1, -2);
  };
  auto A = blocks(sys[0]), B = blocks(sys[1]), Cm = blocks(sys[2]);
  auto X = x.view({no, nm, n, m});
  double err = 0., res = 0.;
  for (int p = 0; p < no; ++p)
    for (int q = 0; q < nm; ++q) {
      auto D = torch::zeros({n * m, n * m}, o);
      for (int i = 0; i < n; ++i) {
        int im = (i + n - 1) % n, ip = (i + 1) % n;
        D.slice(0, i * m, i * m + m).slice(1, i * m, i * m + m) += A[p][q][i];
        D.slice(0, i * m, i * m + m).slice(1, im * m, im * m + m) += B[p][q][i];
        D.slice(0, i * m, i * m + m).slice(1, ip * m, ip * m + m) +=
            Cm[p][q][i];
      }
      auto r = rhs[p][q].reshape({n * m});
      auto xd = torch::linalg_solve(D, r);
      auto xc = X[p][q].reshape({n * m});
      err = std::max(err,
                     ((xc - xd).abs().max() / xd.abs().max()).item<double>());
      res =
          std::max(res, ((torch::matmul(D, xc) - r).abs().max() / r.abs().max())
                            .item<double>());
    }
  return {err, res};
}

}  // namespace

// (i) the cyclic block Thomas + block Woodbury solve against a dense solve of
// the same periodic block system, full (9) and partial (1) matrices, x2, x3
TEST(VicCyclic, MatchesDenseSolve) {
  for (int scheme : {9, 1})
    for (int dir : {2, 3}) {
      auto [err, res] = dense_check(dir, scheme);
      std::printf(
          "[vic-cyclic] dense scheme %d dir %d: max rel |x - x_dense| %.3e, "
          "max rel residual |A x - r| %.3e\n",
          scheme, dir, err, res);
      EXPECT_LT(err, 1.e-11) << "scheme " << scheme << " dir " << dir;
      EXPECT_LT(res, 1.e-12) << "scheme " << scheme << " dir " << dir;
    }
}

// (iii) a periodic line split over blocks is refused, never lagged
TEST(VicCyclic, DecomposedPeriodicLineIsRefused) {
  for (int dir : {2, 3}) {
    auto b = periodic_block(4, 8, 8, 9, "[1, 2, 3]", "s");
    auto icorr = b->phydro->picorr;
    EXPECT_NO_THROW(icorr->check_line_extent(dir));
    EXPECT_TRUE(icorr->line_topology(dir).first);
    // the same block as one of two along x_dir
    auto lo = b->options->layout();
    if (dir == 2)
      lo->px(2);
    else
      lo->py(2);
    EXPECT_EQ(icorr->line_topology(dir).second, 2);
    try {
      icorr->check_line_extent(dir);
      ADD_FAILURE() << "a split periodic x" << dir << " line was accepted";
    } catch (c10::Error const& e) {
      std::string msg = e.what();
      std::printf("[vic-cyclic] split periodic x%d line: %s\n", dir,
                  msg.substr(0, msg.find('\n')).c_str());
      EXPECT_NE(msg.find("split over nb"), std::string::npos);
    }
    // and the sweep itself refuses it
    auto c = b->pcoord->options;
    auto w = torch::ones({5, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
    auto du = torch::zeros_like(w);
    EXPECT_THROW(icorr->apply_direction(
                     dir, du, w, b->phydro->peos->adiabatic_index(w), 1.),
                 c10::Error);
  }
}

// a non-periodic split line keeps (c)'s lagged inter-block face: no error
TEST(VicCyclic, NonPeriodicSplitLineUnchanged) {
  auto b = periodic_block(4, 8, 1, 9, "[1, 2]", "np");
  auto lo = b->options->layout();
  lo->periodic_x(false);
  lo->px(2);
  EXPECT_FALSE(b->phydro->picorr->line_topology(2).first);
  EXPECT_NO_THROW(b->phydro->picorr->check_line_extent(2));
}

// A periodic line has no ends: rolling the input along it by any number of
// cells rolls the correction (to round-off). This checks the corner coupling
// itself, including the partial matrix's tangential-momentum fold at the
// periodic ends, which a dense solve of the assembled system cannot see
TEST(VicCyclic, ShiftEquivariant) {
  for (int scheme : {9, 1})
    for (int dir : {2, 3}) {
      int n = 10;
      auto b = dir == 2 ? periodic_block(4, n, 1, scheme, "[1, 2]", "r2")
                        : periodic_block(4, 4, n, scheme, "[1, 3]", "r3");
      auto c = b->pcoord->options;
      auto pc = b->pcoord;
      auto o = torch::TensorOptions().dtype(torch::kFloat64);
      auto shape = std::vector<int64_t>{5, c->nc3(), c->nc2(), c->nc1()};
      torch::manual_seed(17 + scheme);
      auto w = torch::zeros(shape, o);
      w[IDN] = 1. + 0.1 * torch::rand(w[IDN].sizes(), o);
      w.narrow(0, IVX, 3) = 30. * torch::randn(w.narrow(0, IVX, 3).sizes(), o);
      w[IPR] = 1.e5 * (1. + 0.1 * torch::rand(w[IPR].sizes(), o));
      auto du = torch::zeros(shape, o);
      du[IDN] = 1.e-3 * torch::randn(du[IDN].sizes(), o);
      du.narrow(0, IVX, 3) =
          0.1 * torch::randn(du.narrow(0, IVX, 3).sizes(), o);
      du[IPR] = 1.e2 * torch::randn(du[IPR].sizes(), o);
      int axis = dir == 2 ? 2 : 1;  // the line axis of [nvar, k, j, i]
      int lo = dir == 2 ? pc->jl() : pc->kl();
      auto inner = [&](torch::Tensor const& t) {
        return t.narrow(axis, lo, n);
      };
      auto roll = [&](torch::Tensor const& t, int s) {  // interior only
        auto out = t.clone();
        inner(out).copy_(torch::roll(inner(t), s, axis));
        return out;
      };
      double worst = 0., size = 0.;
      auto g = [&](torch::Tensor const& ww) {
        return b->phydro->peos->adiabatic_index(ww);
      };
      auto du0 = du.clone();
      auto c0 = b->phydro->picorr->apply_direction(dir, du0, w, g(w), 0.02);
      auto c0i = inner(c0).clone();
      size = c0i.abs().max().item<double>();
      for (int s : {1, 3, 7}) {
        auto ws = roll(w, s), dus = roll(du, s);
        auto cs = b->phydro->picorr->apply_direction(dir, dus, ws, g(ws), 0.02);
        auto diff = (inner(cs) - torch::roll(c0i, s, axis)).abs().max();
        worst = std::max(worst, diff.item<double>());
      }
      std::printf(
          "[vic-cyclic] shift scheme %d dir %d: max |S(roll u) - roll S(u)| "
          "= %.3e (max |S(u)| %.3e)\n",
          scheme, dir, worst, size);
      EXPECT_LT(worst, 1.e-11 * size) << "scheme " << scheme << " dir " << dir;
    }
}
