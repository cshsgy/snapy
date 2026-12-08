// C/C++
#include <cmath>

// snap
#include <snap/snap.h>

#include <snap/coord/coord_utils.hpp>
#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/layout/seam_register.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/mesh/precision_policy.hpp>

#include "../eos/equation_of_state.hpp"
#include "../hydro/hydro.hpp"
#include "multirate.hpp"

namespace snap {

namespace {
// the exchange of the perturbation rows: its own phyid (0 <= phyid < 64),
// distinct from the state exchanges of the step
constexpr int kMultiratePhyid = 9;
// faces j = 3 .. N-3 of a direction with N cells (the left face of cell j
// sits between cells j-1 and j): the faces whose upwind5 stencils lie inside
// the deck's three ghost layers. They are the faces of the interior cells
// 3 .. N-4, with no slack (design section 1)
constexpr int kFirstFace = 3;
}  // namespace

MultirateImpl::MultirateImpl(MeshBlockImpl* pmb, int substeps)
    : _pmb(pmb), _n(substeps) {
  TORCH_CHECK(substeps >= 0, "integration/multirate/substeps must be >= 0");
  TORCH_CHECK(pmb->options->intg()->type() == "rk3s4",
              "integration/multirate needs integration type rk3s4, got ",
              pmb->options->intg()->type());
  TORCH_CHECK(pmb->pcoord->options->nghost() >= 3,
              "integration/multirate: the upwind5 stencil needs nghost >= 3, "
              "the deck has ",
              pmb->pcoord->options->nghost());
  // the abscissae of the Shu-Osher weights: c_i = w1 c_{i-1} + w2 (w0 + w1
  // = 1), c_{-1} = 0
  double prev = 0.;
  for (auto const& w : pmb->pintg->stages) {
    double c = w.wght1() * prev + w.wght2();
    _c.push_back(c);
    prev = c;
  }
  _sphere = pmb->pcoord->options->type() == "gnomonic-equiangle";
  _dir[0] = Dir{1, IVY, IVZ};  // x2: dim 1 of a [nc3, nc2, nc1] row
  _dir[1] = Dir{0, IVZ, IVY};  // x3: dim 0
  _opts =
      SyncOptions().type(kConserved).interpolate(true).phyid(kMultiratePhyid);
  _seam = pmb->options->multirate_seam_correction();
}

int MultirateImpl::stage_substeps(int stage) const {
  return std::max(1, static_cast<int>(std::ceil(_n * _c.at(stage) - 1e-9)));
}

void MultirateImpl::fixed_(char const* name, torch::Tensor& slot,
                           torch::Tensor const& like, torch::ScalarType dtype) {
  fixed_(name, slot, like.sizes(), like.options().dtype(dtype));
}

void MultirateImpl::fixed_(char const* name, torch::Tensor& slot,
                           at::IntArrayRef sizes,
                           torch::TensorOptions const& opt) {
  if (slot.defined() && slot.sizes() == sizes &&
      slot.options().type_equal(opt) && slot.device() == opt.device())
    return;
  slot = torch::zeros(sizes, opt);
  _pmb->_state.register_storage(std::string("multirate.") + name, slot);
}

torch::Tensor MultirateImpl::interior_(torch::Tensor const& t) const {
  auto const& c = *_pmb->pcoord;
  int d = t.dim();  // [rows,] nc3, nc2, nc1
  return t.narrow(d - 3, c.kl(), c.ku() - c.kl() + 1)
      .narrow(d - 2, c.jl(), c.ju() - c.jl() + 1)
      .narrow(d - 1, c.il(), c.iu() - c.il() + 1);
}

void MultirateImpl::begin_step(Variables const& vars) {
  auto const& u = vars.at("hydro_u");
  auto const& w = vars.at("hydro_w");
  TORCH_CHECK(u.scalar_type() == torch::kFloat64,
              "integration/multirate runs the FP64 state only");
  TORCH_CHECK(!_pmb->phydro->has_reference(),
              "integration/multirate does not run on an anomaly state");
  auto const& c = *_pmb->pcoord;
  // a direction with one cell (a 2-D deck) has no fast operator; a resolved
  // one needs the upwind5 stencil inside the three ghost layers
  for (int a = 0; a < 2; ++a) {
    int N = u.size(_dir[a].dim + 1);
    _active[a] = N > 1;
    TORCH_CHECK(!_active[a] || N >= 7,
                "integration/multirate: a resolved horizontal direction needs "
                "at least 7 cells for the upwind5 stencil, got ",
                N);
  }
  _device = u.device();
  auto opt = u.options();
  fixed_("ybar", _ybar, u, u.scalar_type());
  fixed_("e", _e, u, u.scalar_type());
  fixed_("yrk", _yrk, u, u.scalar_type());
  for (int a = 0; a < 2; ++a) {
    fixed_(a == 0 ? "ff2" : "ff3", _ff[a], u, u.scalar_type());
    fixed_(a == 0 ? "avg2" : "avg3", _avg[a], u, u.scalar_type());
  }
  // the fast flux's register (kFlux FP64 for the FP64 state), on the state's
  // device; its totals are the seam-reconciled averaged fast fluxes
  if (!_reg_ready || !_reg.total(2).defined() ||
      _reg.total(2).device() != u.device() ||
      _reg.total(2).size(0) != u.size(0)) {
    RegisterRequest req;
    _reg.reset(&c, PrecisionPolicy(_pmb->options->hydro()->precision()),
               static_cast<int>(u.size(0)), req);
    // reset allocates on the host; the hydro's register follows its module
    // to the device as buffers (Module::to sets the data in place), so this
    // one is moved the same way: set_data keeps every holder's reference
    auto move = [&](torch::Tensor t) {
      if (t.defined() && t.device() != u.device()) t.set_data(t.to(u.device()));
    };
    for (int d = 1; d <= 3; ++d) move(_reg.total(d));
    auto& mon = _reg.monitor();
    move(mon.counters);
    move(mon.minima);
    move(mon.retry_flags);
    if (mon.counters.defined()) mon.place_amount_storage(u.device());
    _reg_ready = true;
    for (int d = 1; d <= 3; ++d)
      if (_reg.total(d).defined())
        _pmb->_state.register_storage("multirate.reg" + std::to_string(d),
                                      _reg.total(d));
  }
  _reg.begin_step();
  // the frozen coefficients of the step state (design section 1): rho, c,
  // rho c, h = c^2 / (gamma - 1) in the at-rest form, dp_fast = (gamma - 1) dE
  auto [gamma, cs] = _pmb->phydro->peos->gamma_sound_speed(w);
  int ni = c.iu() - c.il() + 1;
  auto x1 = [&](torch::Tensor const& t) { return t.narrow(-1, c.il(), ni); };
  auto rho = x1(w[IDN]).to(opt);
  cs = x1(cs).to(opt);
  gamma = x1(gamma).to(opt);
  fixed_("rho", _rho, rho, u.scalar_type());
  fixed_("rhoc", _rhoc, rho, u.scalar_type());
  fixed_("gm1", _gm1, rho, u.scalar_type());
  fixed_("h", _h, rho, u.scalar_type());
  _rho.copy_(rho);
  _rhoc.copy_(rho * cs);
  _gm1.copy_(gamma - 1.);
  _h.copy_(cs * cs / _gm1);
  if (_sphere) {
    _cos =
        x1(c.cosine_cell_kj.expand({u.size(1), u.size(2), u.size(3)})).to(opt);
    _sin = x1(c.sine_cell_kj.expand({u.size(1), u.size(2), u.size(3)})).to(opt);
  }
  for (int a = 0; a < 2; ++a)
    if (_active[a]) freeze_direction_(a);
}

void MultirateImpl::freeze_direction_(int a) {
  auto const& c = *_pmb->pcoord;
  auto const& d = _dir[a];
  int N = _rho.size(d.dim);
  int nf = N - 5;                                     // faces 3 .. N-3
  auto cell = [&](torch::Tensor const& x, int off) {  // cell j + off
    return x.narrow(d.dim, kFirstFace + off, nf);
  };
  auto face_mean = [&](torch::Tensor const& x) {
    return 0.5 * (cell(x, -1) + cell(x, 0));
  };
  auto opt = _rho.options();
  auto rho_f = face_mean(_rho);
  auto rhoc_f = face_mean(_rhoc);
  auto h_f = face_mean(_h);
  fixed_(a == 0 ? "rho_f2" : "rho_f3", _rho_f[a], rho_f, _rho.scalar_type());
  fixed_(a == 0 ? "inv2rhoc_f2" : "inv2rhoc_f3", _inv2rhoc_f[a], rho_f,
         _rho.scalar_type());
  fixed_(a == 0 ? "h_f2" : "h_f3", _h_f[a], rho_f, _rho.scalar_type());
  _rho_f[a].copy_(rho_f);
  _inv2rhoc_f[a].copy_(0.5 / rhoc_f);
  _h_f[a].copy_(h_f);
  // the face areas of the computable faces and the volumes of the interior
  // cells of the direction, x1 interior only
  int ni = c.iu() - c.il() + 1;
  auto area = (a == 0 ? c.face_area2() : c.face_area3())
                  .narrow(d.dim, kFirstFace, nf)
                  .narrow(-1, c.il(), ni)
                  .to(opt);
  auto vol = c.cell_volume()
                 .narrow(d.dim, kFirstFace, nf - 1)
                 .narrow(-1, c.il(), ni)
                 .to(opt);
  _area[a] = area.contiguous();
  _vol[a] = vol.contiguous();
  // the metric source S_n = D_n(R_f^{-1}(1, 0)): the divergence of the unit
  // normal face field of the direction, taken back to covariant components
  // (design section 1); zero on a uniform Cartesian grid
  auto& ff = _ff[a];
  ff.zero_();
  ff[d.nrow].narrow(d.dim, kFirstFace, nf).narrow(-1, c.il(), ni).fill_(1.);
  if (_sphere) {
    if (a == 0)
      c.flux2global2_(ff);
    else
      c.flux2global3_(ff);
  }
  auto S = torch::stack({divergence_(ff[IVY], a), divergence_(ff[IVZ], a)});
  _S[a] = S.contiguous();
  ff.zero_();
}

torch::Tensor MultirateImpl::divergence_(torch::Tensor const& f, int a) const {
  auto const& c = *_pmb->pcoord;
  auto const& d = _dir[a];
  int N = f.size(d.dim);
  int nf = N - 5;
  int ni = c.iu() - c.il() + 1;
  auto amount =
      _area[a] * f.narrow(d.dim, kFirstFace, nf).narrow(-1, c.il(), ni);
  return (amount.narrow(d.dim, 1, nf - 1) - amount.narrow(d.dim, 0, nf - 1)) /
         _vol[a];
}

torch::Tensor MultirateImpl::normal_velocity_(torch::Tensor const& e,
                                              int a) const {
  // the at-rest velocity perturbation: the covariant momentum rows over rho,
  // raised to contravariant components at the cell (coord_vec_raise_ with the
  // cell cosine), then the face-normal component in the cell's local
  // orthonormal frame (prim2local2_/3_ scale the normal row by sin theta);
  // the identity on a Cartesian grid
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  auto v = e.narrow(0, IVX, 3).narrow(-1, c.il(), ni) / _rho;
  if (!_sphere) return v[a + 1];
  coord_vec_raise_(v, _cos);
  return v[a + 1] * _sin;
}

void MultirateImpl::godunov_(torch::Tensor const& e, int a,
                             torch::Tensor& dp_star,
                             torch::Tensor& du_star) const {
  auto const& c = *_pmb->pcoord;
  auto const& d = _dir[a];
  int ni = c.iu() - c.il() + 1;
  auto dp = _gm1 * e[IPR].narrow(-1, c.il(), ni);
  auto un = normal_velocity_(e, a);
  auto wp = dp + _rhoc * un;
  auto wm = dp - _rhoc * un;
  int N = e.size(d.dim + 1);
  int nf = N - 5;
  auto cell = [&](torch::Tensor const& x, int off) {
    return x.narrow(d.dim, kFirstFace + off, nf);
  };
  // the linear fifth-order upwind reconstruction (the optimal weights of
  // weno5, no nonlinear weights) of each characteristic, biased by its own
  // direction: w+ moves +, w- moves -
  auto wp_f = (2. * cell(wp, -3) - 13. * cell(wp, -2) + 47. * cell(wp, -1) +
               27. * cell(wp, 0) - 3. * cell(wp, 1)) /
              60.;
  auto wm_f = (-3. * cell(wm, -2) + 27. * cell(wm, -1) + 47. * cell(wm, 0) -
               13. * cell(wm, 1) + 2. * cell(wm, 2)) /
              60.;
  dp_star = 0.5 * (wp_f + wm_f);
  du_star = (wp_f - wm_f) * _inv2rhoc_f[a];
}

void MultirateImpl::forward_(torch::Tensor& e, StepDt tau) {
  // momentum rows: dm_h <- dm_h - tau sum_n [ D_n(R_f^{-1}(dp*, 0)) - dp S_n ]
  // from the state at the substep's start, both directions at once
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  std::array<torch::Tensor, 2> tend;
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 5;
    torch::Tensor dp_star, du_star;
    godunov_(e, a, dp_star, du_star);
    auto& ff = _ff[a];
    // the face frame rotation writes both momentum rows: start from zero
    ff.narrow(0, IVY, 2).zero_();
    ff[d.nrow]
        .narrow(d.dim, kFirstFace, nf)
        .narrow(-1, c.il(), ni)
        .copy_(dp_star);
    if (_sphere) {
      if (a == 0)
        c.flux2global2_(ff);
      else
        c.flux2global3_(ff);
    }
    auto dp = (_gm1 * e[IPR].narrow(-1, c.il(), ni))
                  .narrow(d.dim, kFirstFace, nf - 1);
    tend[a] = torch::stack({divergence_(ff[IVY], a) - dp * _S[a][0],
                            divergence_(ff[IVZ], a) - dp * _S[a][1]});
    // the substep-averaged fast momentum flux of the direction, covariant;
    // the operator-zero path keeps every call but accumulates nothing, so
    // the seam and tracer corrections see a zero flux
    if (_n > 0) _avg[a].narrow(0, IVY, 2).add_(ff.narrow(0, IVY, 2));
  }
  if (_n == 0) return;
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 5;
    for (int r = 0; r < 2; ++r)
      e[IVY + r]
          .narrow(-1, c.il(), ni)
          .narrow(d.dim, kFirstFace, nf - 1)
          .sub_(tau * tend[a][r]);
  }
}

void MultirateImpl::backward_(torch::Tensor& e, StepDt tau) {
  // mass and energy rows from the updated momentum and the substep-start
  // pressure: drho <- drho - tau sum_n D_n(rho_f du*), dE <- dE - tau sum_n
  // D_n(h_f rho_f du*)
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  std::array<torch::Tensor, 2> drho, de;
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 5;
    torch::Tensor dp_star, du_star;
    godunov_(e, a, dp_star, du_star);
    auto frho = _rho_f[a] * du_star;
    auto fe = _h_f[a] * frho;
    auto& ff = _ff[a];
    ff[IDN].narrow(d.dim, kFirstFace, nf).narrow(-1, c.il(), ni).copy_(frho);
    ff[IPR].narrow(d.dim, kFirstFace, nf).narrow(-1, c.il(), ni).copy_(fe);
    drho[a] = divergence_(ff[IDN], a);
    de[a] = divergence_(ff[IPR], a);
    if (_n > 0) {
      _avg[a][IDN].add_(ff[IDN]);
      _avg[a][IPR].add_(ff[IPR]);
    }
  }
  if (_n == 0) return;
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 5;
    e[IDN]
        .narrow(-1, c.il(), ni)
        .narrow(d.dim, kFirstFace, nf - 1)
        .sub_(tau * drho[a]);
    e[IPR]
        .narrow(-1, c.il(), ni)
        .narrow(d.dim, kFirstFace, nf - 1)
        .sub_(tau * de[a]);
  }
}

void MultirateImpl::exchange_(torch::Tensor& e) {
  // the perturbation in the full hydro_u row layout through the conserved
  // interpolating path (design section 2): the cubed-sphere exchange rotates
  // the momentum rows as one vector, drho and dE pass unrotated, dm_1 is
  // zero and stays zero; inside a captured stage this is a cut
  Variables ev;
  ev["hydro_u"] = e;
  _pmb->exchange(ev, _opts);
}

void MultirateImpl::combine(torch::Tensor& hydro_u, torch::Tensor const& u0,
                            torch::Tensor const& du, StepDt dt, int stage) {
  TORCH_CHECK(_e.defined() && _e.sizes() == hydro_u.sizes() &&
                  _e.device() == hydro_u.device(),
              "MultirateImpl::combine before begin_step");
  auto const& w = _pmb->pintg->stages.at(stage);
  double ci = _c.at(stage);
  int ni = stage_substeps(stage);
  // the explicit stage result Y_i^rk = w0 u0 + w1 Y_{i-1} + w2 du (the stage
  // tendency du of the hydro forward already carries dt, as the RK combine
  // reads it), so that c_i dt F_i = Y_i^rk - u0 and the forcing increment
  // per substep is (Y_i^rk - u0) / n_i: no dt here, no host read
  _yrk.copy_(du);
  _yrk.mul_(w.wght2()).add_(u0, w.wght0()).add_(hydro_u, w.wght1());
  _yrk.sub_(u0).div_(static_cast<double>(ni));
  // the forcing state Ybar_i = (w1 c_{i-1} Ybar_{i-1} + w2 Y_{i-1}) / c_i,
  // Ybar_0 = u0 (the stage forced by u0 alone)
  if (stage == 0) {
    _ybar.copy_(u0);
  } else {
    double cp = _c.at(stage - 1);
    _ybar.mul_(w.wght1() * cp / ci).add_(hydro_u, w.wght2() / ci);
  }
  // restart from u0: e = u0 - Ybar_i, its ghosts the exchanged ones of u0 and
  // of the stage states that formed Ybar_i (the exchange is linear)
  _e.copy_(u0).sub_(_ybar);
  for (int a = 0; a < 2; ++a) _avg[a].zero_();
  // tau = c_i dt / n_i from the device dt (V3 D), n_i fixed per stage
  StepDt tau = dt / (static_cast<double>(ni) / ci);
  // the forcing increment of a substep: the momentum and other rows after the
  // forward update, the mass and energy rows after the backward one, so the
  // backward flux reads the pressure of the substep's start (section 1)
  auto force = [&](bool mass_energy) {
    for (int r = 0; r < _e.size(0); ++r) {
      bool me = r == IDN || r == IPR;
      if (me == mass_energy) interior_(_e[r]).add_(interior_(_yrk[r]));
    }
  };
  for (int m = 0; m < ni; ++m) {
    forward_(_e, tau);
    force(false);
    exchange_(_e);
    backward_(_e, tau);
    force(true);
    exchange_(_e);
  }
  for (int a = 0; a < 2; ++a) _avg[a].div_(static_cast<double>(ni));
  StepDt cdt = dt / (1.0 / ci);  // c_i dt
  seam_correction_(_e, cdt);
  tracer_correction_(_e, cdt);
  hydro_u.copy_(_ybar).add_(_e);
}

void MultirateImpl::substep(torch::Tensor& e, double tau) {
  TORCH_CHECK(_n > 0,
              "multirate substep: substeps is 0 (the operator-zero path)");
  for (int a = 0; a < 2; ++a) _avg[a].zero_();
  forward_(e, StepDt(tau));
  exchange_(e);
  backward_(e, StepDt(tau));
  exchange_(e);
}

void MultirateImpl::seam_correction_(torch::Tensor& e, StepDt cdt) {
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  // the stage's averaged fast flux into the register's totals
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    _reg.total(a + 2).copy_(_avg[a]);
  }
  if (!_seam) return;
  // owner = SeamOwner::lower_rank; the owner's strip, taken to the global
  // Cartesian frame, mapped by the panel edge (order, sign, basis) and
  // written over the non-owner's strip: one flux per seam face. Inside a
  // captured stage the transfer is a cut (exchange_cut), as the slow flux's
  reconcile_panel_seams(_reg, _pmb, kTagMultirateSeams);
  // the non-owner's seam cells: U += -c_i dt D(A_owner' - A_nonowner), the
  // divergence of the strip difference, nonzero on the seam faces only (the
  // face's area over the cell volume, signed by the face's side of the cell)
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 5;
    auto dA = _reg.total(a + 2) - _avg[a];
    for (int r : {IDN, IVY, IVZ, IPR})
      e[r].narrow(-1, c.il(), ni)
          .narrow(d.dim, kFirstFace, nf - 1)
          .sub_(cdt * divergence_(dA[r], a));
  }
}

void MultirateImpl::tracer_correction_(torch::Tensor& e, StepDt cdt) {
  int ns = static_cast<int>(e.size(0)) - ICY;
  if (ns <= 0) return;
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  // the mixing ratios of the forcing state (its ghosts are exchanged ones)
  auto rho = _ybar[IDN].narrow(-1, c.il(), ni);
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 5;
    auto cell = [&](torch::Tensor const& x, int off) {
      return x.narrow(d.dim, kFirstFace + off, nf);
    };
    // the reconciled averaged fast mass flux on the computable faces
    auto A = _reg.total(a + 2)[IDN]
                 .narrow(d.dim, kFirstFace, nf)
                 .narrow(-1, c.il(), ni);
    auto donor_left = A >= 0.;
    auto& ff = _ff[a];
    for (int s = 0; s < ns; ++s) {
      auto q = _ybar[ICY + s].narrow(-1, c.il(), ni) / rho;
      auto qf = torch::where(donor_left, cell(q, -1), cell(q, 0));
      ff[ICY + s]
          .narrow(d.dim, kFirstFace, nf)
          .narrow(-1, c.il(), ni)
          .copy_(A * qf);
      e[ICY + s]
          .narrow(-1, c.il(), ni)
          .narrow(d.dim, kFirstFace, nf - 1)
          .sub_(cdt * divergence_(ff[ICY + s], a));
    }
  }
}

}  // namespace snap
