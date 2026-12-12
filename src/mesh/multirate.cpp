// C/C++
#include <algorithm>
#include <cmath>
#include <cstdlib>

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
#include "multirate_vertical.hpp"

namespace snap {

namespace {
// the exchange of the perturbation rows: its own phyid (0 <= phyid < 64),
// distinct from the state exchanges of the step
constexpr int kMultiratePhyid = 9;
// faces j = ng .. N-ng of a direction with N cells and ng ghost layers (the
// left face of cell j sits between cells j-1 and j): the faces whose upwind5
// stencils lie inside the ghost layers (ng >= 3). They are the faces of the
// interior cells ng .. N-ng-1, with no slack (design section 1); _ng holds
// the deck's nghost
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
  _ng = pmb->pcoord->options->nghost();
  // the EOS scope: the frozen coefficients come from gamma_sound_speed of an
  // ideal gas (dp_fast = (gamma - 1) dE, h = c^2 / (gamma - 1)); the
  // moist-mixture EOS and any other are not supported
  auto eos = pmb->options->hydro()->eos()->type();
  TORCH_CHECK(eos == "ideal-gas" || eos == "ideal-moist",
              "integration/multirate supports the ideal-gas and ideal-moist "
              "equations of state, got ",
              eos);
  // the fast mass flux reaches the hydro species rows through the tracer
  // correction, not the hydro flux register the Scalar module's tracers
  // ride on (scalar.cpp): those would miss it, so such decks are refused
  TORCH_CHECK(!pmb->pscalar || pmb->pscalar->nvar() == 0,
              "integration/multirate does not carry Scalar-module tracers "
              "(the fast mass flux is not posted to the hydro flux register); "
              "the deck has ",
              pmb->pscalar ? pmb->pscalar->nvar() : 0, " passive scalar rows");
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
  _fb = pmb->options->multirate_fast_operator() == "fb";
  _vertical = pmb->options->multirate_vertical();
  // fb: the frozen face arrays cover faces 1 .. N-1 and the substeps of an
  // exchange round shrink their face range by two per substep (forward over
  // faces 1+2k .. N-1-2k, backward over 2+2k .. N-2-2k), so the interior is
  // exact with one ghost exchange per (nghost - 2) / 2 + 1 substeps: one per
  // substep at nghost 3, one per two substeps at nghost 4 (the cadence that
  // passed the six-GPU cost gate, ADI thread 1797011073). Variant B keeps
  // its interior face range and two exchanges per substep
  // On the cubed sphere the first substep of a longer round advances the
  // ghost cells too, and the sweep across a ghost column reads the halo's
  // corner blocks, which the panel exchange does not make valid; the next
  // substep carries them into the first interior ring (the D1b clamp cells
  // of ADI thread 1797028167). There every substep ends with an exchange, so
  // the interior only ever reads the exchanged edge rows, as variant B does
  _fo = _fb ? 1 : _ng;
  _per_round = _fb && !_sphere ? (_ng - 2) / 2 + 1 : 1;
  // diagnostic knob (ADI thread 1797049914, the p' after one substep check):
  // SNAPY_MULTIRATE_SUBSTEP_CAP=N runs only the first N substeps of every
  // stage; tau and the forcing per substep stay those of the full loop
  if (char const* cap = std::getenv("SNAPY_MULTIRATE_SUBSTEP_CAP"))
    _cap = std::max(0, std::atoi(cap));
  // the corner null test of ADI thread 1797064501: the vertical update
  // skips the four (nghost + w)^2 corner squares of the block
  if (char const* w = std::getenv("SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP"))
    _corner_skip = std::max(-1, std::atoi(w));
  if (char const* m = std::getenv("SNAPY_MULTIRATE_SEAM_RECONCILE"))
    _seam_substep = _sphere && _seam && std::string(m) == "substep";
  // the linearised kinetic metric source in the fb forward (multirate.hpp)
  if (char const* k = std::getenv("SNAPY_MULTIRATE_METRIC_KINETIC"))
    _metric_kinetic = _sphere && std::atoi(k) > 0;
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
  TORCH_CHECK(u.scalar_type() == torch::kFloat64,
              "integration/multirate runs the FP64 state only");
  TORCH_CHECK(!_pmb->phydro->has_reference(),
              "integration/multirate does not run on an anomaly state");
  // the frozen coefficients come from the step's conserved state: the
  // primitives in vars may predate the previous step's saturation and
  // chemistry (they are refreshed at the next advance), so convert here.
  // The conversion limits its input and books into the EfStatus (floor
  // marks, hit counters): the live state must keep whatever the step's
  // own limiter is to find and flag (the retry signal of check_redo), so
  // the input is a clone and the status slots are put back afterwards
  std::array<torch::Tensor, EfStatus::kNumSlots> saved;
  for (int s = 0; s < EfStatus::kNumSlots; ++s) {
    auto const& t = _pmb->pefs->slot(EfStatus::Slot(s));
    if (t.defined()) saved[s] = t.clone();
  }
  auto w = _pmb->phydro->peos->compute("U->W", {u.clone()});
  for (int s = 0; s < EfStatus::kNumSlots; ++s)
    if (saved[s].defined()) _pmb->pefs->slot(EfStatus::Slot(s)).copy_(saved[s]);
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
  fixed_("cf", _cf, u, u.scalar_type());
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
    if (_metric_kinetic) {
      // the step state's contravariant tangential velocities (the hydro's
      // prim rows) and the cell sin^2 for the kinetic metric source
      fixed_("vbar2", _vbar[0], rho, u.scalar_type());
      fixed_("vbar3", _vbar[1], rho, u.scalar_type());
      _vbar[0].copy_(x1(w[IVZ]).to(opt));
      _vbar[1].copy_(x1(w[IVY]).to(opt));
      _sin2 = 1. - _cos * _cos;
    }
  }
  for (int a = 0; a < 2; ++a)
    if (_active[a]) freeze_direction_(a);
  if (_vertical) {
    fixed_("avg1", _avg1, u, u.scalar_type());
    fixed_("q", _q, u, u.scalar_type());
    fixed_("qs", _qs, u, u.scalar_type());
    freeze_vertical_();
  }
}

void MultirateImpl::freeze_vertical_() {
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  TORCH_CHECK(ni >= 2, "integration/multirate/vertical needs nx1 >= 2");
  auto opt = _rho.options();
  int64_t nc3 = _rho.size(0), nc2 = _rho.size(1);
  // face f = the lower face of interior cell f; the walls take their cell
  auto face_mean1 = [&](torch::Tensor const& x) {
    return torch::cat({x.narrow(-1, 0, 1),
                       0.5 * (x.narrow(-1, 0, ni - 1) + x.narrow(-1, 1, ni - 1)),
                       x.narrow(-1, ni - 1, 1)},
                      -1);
  };
  fixed_("cf1", _cf1, {nc3, nc2, ni + 1}, opt);
  fixed_("hf1", _hf1, {nc3, nc2, ni + 1}, opt);
  fixed_("area1", _area1, {nc3, nc2, ni + 1}, opt);
  fixed_("vol1", _vol1, {nc3, nc2, ni}, opt);
  fixed_("vflux", _vflux, {3, nc3, nc2, ni + 1}, opt);
  fixed_("vscratch", _vscratch, {nc3, nc2, ni, 6}, opt);
  _cf1.copy_(face_mean1(_rhoc / _rho));
  _hf1.copy_(face_mean1(_h));
  // the relief time of one update: kappa acoustic crossings of the thinnest
  // layer (a host constant: the fast loop's substep may be a device dt)
  if (char const* k = std::getenv("SNAPY_MULTIRATE_VERTICAL_COURANT"))
    _kappa_v = std::atof(k);
  auto dz = c.cell_volume().narrow(-1, c.il(), ni).to(opt) /
            c.face_area1().narrow(-1, c.il(), ni).to(opt);
  // on the device: begin_step may run inside a captured stage (no .item())
  fixed_("tauv", _tau_v, {}, opt.dtype(torch::kFloat64));
  _tau_v.copy_(_kappa_v * dz.min() / (_rhoc / _rho).max());
  auto area = c.face_area1();
  TORCH_CHECK(area.dim() == 3 && area.size(-1) >= c.il() + ni + 1,
              "integration/multirate/vertical: face_area1 has no x1 faces");
  _area1.copy_(area.narrow(-1, c.il(), ni + 1).to(opt));
  _vol1.copy_(c.cell_volume().narrow(-1, c.il(), ni).to(opt));
}

void MultirateImpl::vertical_solve_(torch::Tensor& e, StepDt tau) {
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  TORCH_CHECK(_vol1.defined(), "multirate vertical: before begin_step");
  TORCH_CHECK(e.scalar_type() == torch::kFloat64 && e.stride(3) == 1 &&
                  e.size(1) == _vol1.size(0) && e.size(2) == _vol1.size(1),
              "multirate vertical_: e must be an FP64 [nvar, nc3, nc2, nc1] "
              "row-contiguous state");
  FastVerticalArgs a;
  a.e = e.data_ptr<double>() + c.il();
  a.es0 = e.stride(0);
  a.es1 = e.stride(1);
  a.es2 = e.stride(2);
  a.gm1 = _gm1.data_ptr<double>();
  a.cf = _cf1.data_ptr<double>();
  a.hf = _hf1.data_ptr<double>();
  a.area = _area1.data_ptr<double>();
  a.vol = _vol1.data_ptr<double>();
  a.flux = _vflux.data_ptr<double>();
  a.scratch = _vscratch.data_ptr<double>();
  a.nc3 = static_cast<int>(_vol1.size(0));
  a.nc2 = static_cast<int>(_vol1.size(1));
  a.ni = ni;
  a.tau = tau.on_device() ? 0. : tau.value();
  a.tau_device = tau.on_device() ? tau.tensor().data_ptr<double>() : nullptr;
  a.ng = _ng;
  a.corner_skip = _corner_skip;
  auto const& hopt = _pmb->phydro->options;
  a.grav = hopt->grav() ? hopt->grav()->grav1() : 0.;
  at::native::call_fast_vertical(e.device().type(), e.device(), a);
}

void MultirateImpl::vertical_snapshot_(torch::Tensor const& e) {
  if (!_vertical || _n == 0) return;
  for (int row : {IDN, IPR}) _qs[row].copy_(e[row]);
}

void MultirateImpl::vertical_accumulate_(torch::Tensor const& e) {
  if (!_vertical || _n == 0) return;
  for (int row : {IDN, IPR}) _q[row].add_(e[row]).sub_(_qs[row]);
}

void MultirateImpl::vertical_(torch::Tensor& e, StepDt tau) {
  if (_n == 0) return;  // the operator-zero path moves nothing
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  for (int row : {IDN, IVX, IPR}) _qs[row].copy_(_q[row]);
  // the relief runs over the acoustic time _tau_v, not the substep: a
  // local relief of the loop's p', the hydrostatic equilibration of the
  // column stays with the slow stage's implicit solve; kappa <= 0 restores
  // the whole-substep solve of 99bbdfb1 (the corner null test's strength)
  if (_kappa_v > 0.)
    vertical_solve_(_qs, StepDt::device(_tau_v));
  else
    vertical_solve_(_qs, tau);
  // the vertical response of the loop's own deviation goes into e and q
  for (int row : {IDN, IVX, IPR}) {
    e[row].add_(_qs[row]).sub_(_q[row]);
    _q[row].copy_(_qs[row]);
  }
  // the x1 register holds the flux as a rate over the substep tau (the
  // tracer correction applies its average over c_i dt), while the solve
  // moved the mass over tau_v: scale by tau_v / tau so the species follow
  // the dry mass the solve moved (ADI thread 1797066326: at kappa 2 the
  // unscaled rate moved tau / tau_v times the dry mass into the receiving
  // cell, whose dry density then went negative in the stage's solve)
  int r = 0;
  if (_kappa_v > 0.) {
    auto scale = tau.on_device() ? _tau_v / tau.tensor() : _tau_v / tau.value();
    for (int row : {IDN, IVX, IPR})
      _avg1[row].narrow(-1, c.il(), ni + 1).add_(_vflux[r++] * scale);
  } else {
    for (int row : {IDN, IVX, IPR})
      _avg1[row].narrow(-1, c.il(), ni + 1).add_(_vflux[r++]);
  }
}

void MultirateImpl::tracer_correction_x1_(torch::Tensor& e, StepDt cdt) {
  int ns = static_cast<int>(e.size(0)) - ICY;
  if (ns <= 0) return;
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1, nf = ni + 1;
  auto rho = _ybar[IDN].narrow(-1, c.il(), ni);
  // the averaged vertical fast mass flux on the faces (the walls carry none)
  auto A = _avg1[IDN].narrow(-1, c.il(), nf);
  auto donor_left = A >= 0.;
  double dt = cdt.value();
  for (int s = 0; s < ns; ++s) {
    auto q = _ybar[ICY + s].narrow(-1, c.il(), ni) / rho;
    auto qL = torch::cat({q.narrow(-1, 0, 1), q}, -1);       // cell f - 1 of face f
    auto qR = torch::cat({q, q.narrow(-1, ni - 1, 1)}, -1);  // cell f
    auto F = A * torch::where(donor_left, qL, qR);
    auto amount = _area1 * F;
    auto outflow = dt *
                   (amount.narrow(-1, 1, ni).clamp_min(0.) -
                    amount.narrow(-1, 0, ni).clamp_max(0.)) /
                   _vol1;
    auto content =
        (_ybar[ICY + s] + e[ICY + s]).narrow(-1, c.il(), ni).clamp_min(0.);
    auto alpha = torch::where(outflow > content,
                              content / outflow.clamp_min(1e-300),
                              torch::ones_like(content));
    auto one = torch::ones_like(alpha.narrow(-1, 0, 1));
    auto pad = torch::cat({one, alpha, one}, -1);
    auto scale = torch::where(donor_left, pad.narrow(-1, 0, nf),
                              pad.narrow(-1, 1, nf));
    amount = amount * scale;
    e[ICY + s].narrow(-1, c.il(), ni).sub_(
        cdt * ((amount.narrow(-1, 1, ni) - amount.narrow(-1, 0, ni)) / _vol1));
  }
}

void MultirateImpl::freeze_direction_(int a) {
  auto const& c = *_pmb->pcoord;
  auto const& d = _dir[a];
  int N = _rho.size(d.dim);
  int nf = N - 2 * _fo + 1;                           // faces fo .. N-fo
  auto cell = [&](torch::Tensor const& x, int off) {  // cell j + off
    return x.narrow(d.dim, _fo + off, nf);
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
  // the face sine of the direction on the computable faces (section 1: the
  // normal velocity in the face frame is sin theta_f times the contravariant
  // component, as prim2local2_/3_ of the control); 1 on a Cartesian grid
  int ni = c.iu() - c.il() + 1;
  if (_sphere) {
    // the face sine buffers are [nc3, nc2 + 1] and [nc3 + 1, nc2] with
    // trailing singleton dims; one value per face, expanded over x1
    auto sf = a == 0 ? c.sine_face2_kj.narrow(1, _fo, nf)
                     : c.sine_face3_kj.narrow(0, _fo, nf);
    sf = sf.reshape({sf.size(0), sf.size(1), 1});
    _sin_f[a] = sf.expand({sf.size(0), sf.size(1), ni}).to(opt).contiguous();
  } else {
    _sin_f[a] = torch::ones_like(rho_f);
  }
  // the face areas of the computable faces and the volumes of the interior
  // cells of the direction, x1 interior only
  auto area = (a == 0 ? c.face_area2() : c.face_area3())
                  .narrow(d.dim, _fo, nf)
                  .narrow(-1, c.il(), ni)
                  .to(opt);
  auto vol =
      c.cell_volume().narrow(d.dim, _fo, nf - 1).narrow(-1, c.il(), ni).to(opt);
  _area[a] = area.contiguous();
  _vol[a] = vol.contiguous();
  // the metric source S_n = D_n(R_f^{-1}(1, 0)): the divergence of the unit
  // normal face field of the direction, taken back to covariant components
  // (design section 1); zero on a uniform Cartesian grid
  auto& ff = _ff[a];
  ff.zero_();
  ff[d.nrow].narrow(d.dim, _fo, nf).narrow(-1, c.il(), ni).fill_(1.);
  if (_sphere) {
    if (a == 0)
      c.flux2global2_(ff);
    else
      c.flux2global3_(ff);
  }
  auto S = torch::stack(
      {divergence_(ff[IVY], a, _fo), divergence_(ff[IVZ], a, _fo)});
  _S[a] = S.contiguous();
  ff.zero_();
}

torch::Tensor MultirateImpl::region_(torch::Tensor const& t, int o) const {
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  auto r = t.narrow(-1, c.il(), ni);
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    int dim = _dir[a].dim + (t.dim() == 4 ? 1 : 0);
    r = r.narrow(dim, o, r.size(dim) - 2 * o);
  }
  return r;
}

torch::Tensor MultirateImpl::divergence_(torch::Tensor const& f, int a,
                                         int o) const {
  auto const& c = *_pmb->pcoord;
  auto const& d = _dir[a];
  int N = f.size(d.dim);
  int nf = N - 2 * o + 1;  // faces o .. N-o
  int ni = c.iu() - c.il() + 1;
  auto amount = _area[a].narrow(d.dim, o - _fo, nf) *
                f.narrow(d.dim, o, nf).narrow(-1, c.il(), ni);
  return (amount.narrow(d.dim, 1, nf - 1) - amount.narrow(d.dim, 0, nf - 1)) /
         _vol[a].narrow(d.dim, o - _fo, nf - 1);
}

torch::Tensor MultirateImpl::contra_normal_(torch::Tensor const& e,
                                            int a) const {
  // the perturbation velocity dm / rho_bar: the covariant momentum rows over
  // rho, raised to contravariant components at the cell (coord_vec_raise_
  // with the cell cosine); the identity on a Cartesian grid. The face sine
  // is applied at the face, after the reconstruction (godunov_)
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  auto v = e.narrow(0, IVX, 3).narrow(-1, c.il(), ni) / _rho;
  if (!_sphere) return v[a + 1];
  coord_vec_raise_(v, _cos);
  return v[a + 1];
}

void MultirateImpl::godunov_(torch::Tensor const& e, int a,
                             torch::Tensor& dp_star, torch::Tensor& du_star,
                             int o) const {
  auto const& c = *_pmb->pcoord;
  auto const& d = _dir[a];
  int ni = c.iu() - c.il() + 1;
  auto dp = _gm1 * e[IPR].narrow(-1, c.il(), ni);
  // rho c v^a with the contravariant normal component: the face sine comes
  // in at the face, after the reconstruction, as in the control's face frame
  auto q = _rhoc * contra_normal_(e, a);
  int N = e.size(d.dim + 1);
  int nf = N - 2 * o + 1;  // faces o .. N-o
  auto cell = [&](torch::Tensor const& x, int off) {
    return x.narrow(d.dim, o + off, nf);
  };
  auto sin_f = _sin_f[a].narrow(d.dim, o - _fo, nf);
  auto inv2rhoc_f = _inv2rhoc_f[a].narrow(d.dim, o - _fo, nf);
  // the linear fifth-order upwind reconstruction (the optimal weights of
  // weno5, no nonlinear weights) of each characteristic, biased by its own
  // direction: w+ moves +, w- moves -; w+- = dp +- sin theta_f (rho c v^a)
  auto plus = [&](torch::Tensor const& x) {
    return (2. * cell(x, -3) - 13. * cell(x, -2) + 47. * cell(x, -1) +
            27. * cell(x, 0) - 3. * cell(x, 1)) /
           60.;
  };
  auto minus = [&](torch::Tensor const& x) {
    return (-3. * cell(x, -2) + 27. * cell(x, -1) + 47. * cell(x, 0) -
            13. * cell(x, 1) + 2. * cell(x, 2)) /
           60.;
  };
  if (_fb) {
    // fast-operator fb (ADI speed item 3, aam/himplicit/speed/design.md):
    // the centred forward-backward operator. The face state is the mean of
    // the two cells, no characteristic reconstruction: dp* = <dp>_f, du* =
    // sin theta_f <v^a>_f (the normal velocity in the face frame), so the
    // momentum rows see the centred pressure gradient and the mass and
    // energy rows the centred divergence. Same flux bookkeeping (_avg, the
    // seam and tracer corrections) as variant B
    auto mean = [&](torch::Tensor const& x) {
      return 0.5 * (cell(x, -1) + cell(x, 0));
    };
    dp_star = mean(dp);
    du_star = sin_f * mean(q) * (2. * inv2rhoc_f);
    return;
  }
  auto wp_f = plus(dp) + sin_f * plus(q);
  auto wm_f = minus(dp) - sin_f * minus(q);
  dp_star = 0.5 * (wp_f + wm_f);
  du_star = (wp_f - wm_f) * inv2rhoc_f;
}

void MultirateImpl::forward_(torch::Tensor& e, StepDt tau, int o) {
  // momentum rows: dm_h <- dm_h - tau sum_n [ D_n(R_f^{-1}(dp*, 0)) - dp S_n ]
  // from the state at the substep's start, both directions at once, over
  // the cells o .. N-o-1 of each direction
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  std::array<torch::Tensor, 2> tend;
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 2 * o + 1;
    torch::Tensor dp_star, du_star;
    godunov_(e, a, dp_star, du_star, o);
    auto& ff = _ff[a];
    // the face frame rotation writes both momentum rows: start from zero
    ff.narrow(0, IVY, 2).zero_();
    ff[d.nrow].narrow(d.dim, o, nf).narrow(-1, c.il(), ni).copy_(dp_star);
    if (_sphere) {
      if (a == 0)
        c.flux2global2_(ff);
      else
        c.flux2global3_(ff);
    }
  }
  // (the momentum rows are not reconciled across seams in substep mode: the
  // two panels' tangential rows at a seam face differ at O(1) of their own
  // scale while the normal rows agree, and the owner's copy injected into
  // the non-owner's tangential equation every substep made the corner
  // clamps worse; momentum is not a conserved quantity on the sphere)
  // the deviation's contravariant velocity at the cell, for the kinetic
  // metric source (as contra_normal_)
  torch::Tensor dv;
  if (_metric_kinetic) {
    dv = e.narrow(0, IVX, 3).narrow(-1, c.il(), ni) / _rho;
    coord_vec_raise_(dv, _cos);
  }
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 2 * o + 1;
    auto& ff = _ff[a];
    auto dp = (_gm1 * e[IPR].narrow(-1, c.il(), ni)).narrow(d.dim, o, nf - 1);
    auto S0 = _S[a][0].narrow(d.dim, o - _fo, nf - 1);
    auto S1 = _S[a][1].narrow(d.dim, o - _fo, nf - 1);
    tend[a] = torch::stack({divergence_(ff[IVY], a, o) - dp * S0,
                            divergence_(ff[IVZ], a, o) - dp * S1});
    if (_metric_kinetic) {
      // the hydro's lateral metric source on this direction's row is
      // metric x (p + rho v_t^2 sin^2 theta), v_t the other tangential
      // velocity (x_ov_rD x rho v3^2 on the x2 row); S_aa is that metric
      // coefficient (the covariant unit normal at the face is (sin theta,
      // 0)), so the kinetic term's first-order response to the deviation,
      // 2 rho v_bar dv, enters the way dp does
      auto K = (2. * _rho * _vbar[a] * dv[a == 0 ? 2 : 1] * _sin2)
                   .narrow(d.dim, o, nf - 1);
      tend[a][a].sub_((a == 0 ? S0 : S1) * K);
    }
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
    int nf = N - 2 * o + 1;
    for (int r = 0; r < 2; ++r)
      e[IVY + r]
          .narrow(-1, c.il(), ni)
          .narrow(d.dim, o, nf - 1)
          .sub_(tau * tend[a][r]);
  }
}

void MultirateImpl::backward_(torch::Tensor& e, StepDt tau, int o) {
  // mass and energy rows from the updated momentum and the substep-start
  // pressure: drho <- drho - tau sum_n D_n(rho_f du*), dE <- dE - tau sum_n
  // D_n(h_f rho_f du*), over the cells o .. N-o-1 of each direction
  auto const& c = *_pmb->pcoord;
  int ni = c.iu() - c.il() + 1;
  std::array<torch::Tensor, 2> drho, de;
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 2 * o + 1;
    torch::Tensor dp_star, du_star;
    godunov_(e, a, dp_star, du_star, o);
    auto frho = _rho_f[a].narrow(d.dim, o - _fo, nf) * du_star;
    auto fe = _h_f[a].narrow(d.dim, o - _fo, nf) * frho;
    auto& ff = _ff[a];
    ff[IDN].narrow(d.dim, o, nf).narrow(-1, c.il(), ni).copy_(frho);
    ff[IPR].narrow(d.dim, o, nf).narrow(-1, c.il(), ni).copy_(fe);
  }
  // substep seam reconcile: the seam faces take the owner's mass and energy
  // flux before the divergence
  if (_seam_substep) reconcile_ff_(kTagMultirateSeams + 4);
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 2 * o + 1;
    auto& ff = _ff[a];
    drho[a] = divergence_(ff[IDN], a, o);
    de[a] = divergence_(ff[IPR], a, o);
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
    int nf = N - 2 * o + 1;
    e[IDN]
        .narrow(-1, c.il(), ni)
        .narrow(d.dim, o, nf - 1)
        .sub_(tau * drho[a]);
    e[IPR].narrow(-1, c.il(), ni).narrow(d.dim, o, nf - 1).sub_(tau * de[a]);
  }
}

void MultirateImpl::exchange_(torch::Tensor& e) {
  // the perturbation in the full hydro_u row layout through main's conserved
  // interpolating seam exchange (design section 2): this calls
  // _pmb->exchange with interpolate(true) and its own phyid, so the rows go
  // through main's seam exchange and panel rotation (the momentum rows
  // IVX..IVZ rotate as one vector, as hydro_u's do; drho and dE pass
  // unrotated), and no interpolation lives in multirate.cpp; inside a
  // captured stage this is a cut
  Variables ev;
  ev["hydro_u"] = e;
  _pmb->exchange(ev, _opts);
}

void MultirateImpl::combine(torch::Tensor& hydro_u, torch::Tensor const& u0,
                            torch::Tensor const& du, StepDt dt, int stage,
                            bool write) {
  TORCH_CHECK(_e.defined() && _e.sizes() == hydro_u.sizes() &&
                  _e.device() == hydro_u.device(),
              "MultirateImpl::combine before begin_step");
  auto const& w = _pmb->pintg->stages.at(stage);
  double ci = _c.at(stage);
  int ni = stage_substeps(stage);
  // the forcing F_i = sum_j w_ij R(Y_j) of the full-forcing form (section
  // 1, Butcher weights): c_i dt F_i = w1 c_{i-1} dt F_{i-1} + w2 du with the
  // stage tendency du = dt R(Y_{i-1}) of the hydro forward (it carries dt,
  // as the RK combine reads it) and c_0 dt F_0 = 0. The actual Y_{i-1} is
  // not used here: it carries the previous stage's fast increment, which
  // enters through the forcing state Ybar_i only. The forcing increment per
  // substep is c_i dt F_i / n_i: no dt here, no host read
  if (stage == 0) _cf.zero_();
  // the species rows are passive for the fast operator; they follow the
  // control's Shu-Osher combination of the repaired previous stage state,
  // Y_i = w0 u0 + w1 Y_{i-1} + w2 du, not the forcing form u0 + c_i dt F_i
  // below: the two agree in exact arithmetic, but the forcing form sums the
  // stages' tendencies on the unrepaired state and keeps the round-off
  // negatives the EOS limiter zeroed at each stage end, which its species
  // positivity mark then sees (a redo under the library's gate). Only the
  // tracer correction is added to this state, in tracer_correction_
  int ns = static_cast<int>(hydro_u.size(0)) - ICY;
  torch::Tensor species_ssp;
  if (ns > 0)
    species_ssp = u0.narrow(0, ICY, ns) * w.wght0() +
                  hydro_u.narrow(0, ICY, ns) * w.wght1() +
                  du.narrow(0, ICY, ns) * w.wght2();
  _yrk.copy_(du).mul_(w.wght2()).add_(_cf, w.wght1());
  _cf.copy_(_yrk);
  _yrk.div_(static_cast<double>(ni));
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
  if (_vertical) {
    _avg1.zero_();
    _q.zero_();
  }
  // tau = c_i dt / n_i from the device dt (V3 D), n_i fixed per stage
  StepDt tau = dt / (static_cast<double>(ni) / ci);
  // the forcing increment of a substep: the momentum and other rows after the
  // forward update, the mass and energy rows after the backward one, so the
  // backward flux reads the pressure of the substep's start (section 1)
  // fb: the forcing is added over the substep's own region (the cells the
  // fast update wrote, ghosts included), so its ghost rows are exchanged
  // once per stage here: the forcing is constant over the stage's substeps
  if (_fb) exchange_(_yrk);
  auto force = [&](bool mass_energy, int o) {
    for (int r = 0; r < _e.size(0); ++r) {
      bool me = r == IDN || r == IPR;
      if (me != mass_energy) continue;
      if (_fb)
        region_(_e[r], o).add_(region_(_yrk[r], o));
      else
        interior_(_e[r]).add_(interior_(_yrk[r]));
    }
  };
  int nrun = (_cap > 0 && _cap < ni) ? _cap : ni;  // the diagnostic cap
  for (int m = 0; m < nrun; ++m) {
    if (!_fb) {
      forward_(_e, tau, _ng);
      force(false, _ng);
      exchange_(_e);
      vertical_snapshot_(_e);
      backward_(_e, tau, _ng);
      vertical_accumulate_(_e);
      force(true, _ng);
      if (_vertical) vertical_(_e, tau);
      exchange_(_e);
      continue;
    }
    // fb cadence: substep k of an exchange round runs the forward update
    // over faces 1+2k .. N-1-2k and the backward one over 2+2k .. N-2-2k;
    // the round's last substep (or the stage's) is followed by the exchange
    int k = m % _per_round;
    forward_(_e, tau, 1 + 2 * k);
    force(false, 1 + 2 * k);
    vertical_snapshot_(_e);
    backward_(_e, tau, 2 + 2 * k);
    vertical_accumulate_(_e);
    force(true, 2 + 2 * k);
    // the vertical outlet of the substep's horizontal convergence (ADI
    // thread 1797051161): the column update after the horizontal halves,
    // as WRF's acoustic step solves w and p vertically implicitly with the
    // horizontal divergence of the updated momenta known
    if (_vertical) vertical_(_e, tau);
    if (k == _per_round - 1 || m == nrun - 1) exchange_(_e);
  }
  for (int a = 0; a < 2; ++a) _avg[a].div_(static_cast<double>(nrun));
  if (_vertical) _avg1.div_(static_cast<double>(nrun));
  StepDt cdt = dt / (1.0 / ci);  // c_i dt
  seam_correction_(_e, cdt);
  // Ybar_i + e = the Shu-Osher species state before the tracer correction
  if (ns > 0)
    _e.narrow(0, ICY, ns).copy_(species_ssp - _ybar.narrow(0, ICY, ns));
  tracer_correction_(_e, cdt);
  if (_vertical) tracer_correction_x1_(_e, cdt);
  // the operator-zero path leaves Y_i to the control's own combine
  // (bitwise main); the bookkeeping above ran as for n > 0
  if (write) hydro_u.copy_(_ybar).add_(_e);
}

void MultirateImpl::substep(torch::Tensor& e, double tau) {
  TORCH_CHECK(_n > 0,
              "multirate substep: substeps is 0 (the operator-zero path)");
  for (int a = 0; a < 2; ++a) _avg[a].zero_();
  forward_(e, StepDt(tau), _ng);
  exchange_(e);
  if (_vertical) {
    _avg1.zero_();
    _q.zero_();
  }
  vertical_snapshot_(e);
  backward_(e, StepDt(tau), _ng);
  vertical_accumulate_(e);
  if (_vertical) vertical_(e, StepDt(tau));
  exchange_(e);
}

void MultirateImpl::reconcile_ff_(int tag) {
  // both directions' face flux buffers through the flux register's totals,
  // mass and energy rows: every block receives its peer's strip on every
  // seam side exactly once, and the seam faces of both sides then take the
  // mean of the two panels' fluxes (the mapping is linear, so the means
  // agree across the seam and the flux is conservative). An owner copy
  // cured the receiving side only: on D1b the stage-2 clamp columns per
  // panel followed the number of seams each panel owned (ADI thread
  // 1797071492), and flipping the owner rule moved them
  auto load = [&]() {
    for (int a = 0; a < 2; ++a) {
      if (!_active[a]) continue;
      _reg.total(a + 2).copy_(_ff[a]);
      _reg.total(a + 2).narrow(0, IVX, 3).zero_();
    }
  };
  std::array<torch::Tensor, 2> peer;
  load();
  // one round: on a seam with a remote peer both sides send and take; a
  // same-process peer takes the lower-owns direction here and the other in
  // the completion pass below (a no-op with one block per rank)
  reconcile_panel_seams(_reg, _pmb, tag, kSeamBothRemote);
  for (int a = 0; a < 2; ++a)
    if (_active[a]) peer[a] = _reg.total(a + 2) - _ff[a];  // the received difference, pass 1
  load();
  reconcile_panel_seams(_reg, _pmb, tag + 2, kSeamHigherLocal);
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    peer[a].add_(_reg.total(a + 2)).sub_(_ff[a]);  // plus pass 2: one of the two is nonzero per seam face
    for (int r : {IDN, IPR}) _ff[a][r].add_(peer[a][r], 0.5);
  }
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
  reconcile_panel_seams(_reg, _pmb, kTagMultirateSeams, kSeamLowerOwns);
  // the non-owner's seam cells: U += -c_i dt D(A_owner' - A_nonowner), the
  // divergence of the strip difference, nonzero on the seam faces only (the
  // face's area over the cell volume, signed by the face's side of the cell)
  for (int a = 0; a < 2; ++a) {
    if (!_active[a]) continue;
    auto const& d = _dir[a];
    int N = e.size(d.dim + 1);
    int nf = N - 2 * _ng + 1;
    auto dA = _reg.total(a + 2) - _avg[a];
    if (_seam_substep) continue;  // the substep reconcile left nothing to add
    for (int r : {IDN, IVY, IVZ, IPR})
      e[r].narrow(-1, c.il(), ni)
          .narrow(d.dim, _ng, nf - 1)
          .sub_(cdt * divergence_(dA[r], a, _ng));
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
    int nf = N - 2 * _ng + 1;
    auto cell = [&](torch::Tensor const& x, int off) {
      return x.narrow(d.dim, _ng + off, nf);
    };
    // the reconciled averaged fast mass flux on the computable faces
    auto A =
        _reg.total(a + 2)[IDN].narrow(d.dim, _ng, nf).narrow(-1, c.il(), ni);
    auto donor_left = A >= 0.;
    auto& ff = _ff[a];
    double dt = cdt.value();
    for (int s = 0; s < ns; ++s) {
      auto q = _ybar[ICY + s].narrow(-1, c.il(), ni) / rho;
      auto qf = torch::where(donor_left, cell(q, -1), cell(q, 0));
      auto F = A * qf;
      // positivity (Zalesak's outflow limiter): a cell whose outgoing fast
      // tracer flow over c_i dt exceeds its content (Ybar + e, the state the
      // correction is applied to) has every outgoing face flux scaled by
      // content / outflow, on both sides of the face, so the row stays
      // conservative and non-negative; cells with enough content see the
      // flux unchanged. Without it a near-empty condensate cell next to a
      // cloud edge goes negative inside a stage at C_big >~ 1.2, the EOS
      // limiter repairs it and marks the step (a redo under the library's
      // gate, a failed step at a fixed dt)
      // the frozen face arrays cover faces _fo .. N-_fo (1 .. N-1 for fb),
      // the correction the computable faces _ng .. N-_ng
      auto amount = _area[a].narrow(d.dim, _ng - _fo, nf) * F;
      auto outflow = dt *
                     (amount.narrow(d.dim, 1, nf - 1).clamp_min(0.) -
                      amount.narrow(d.dim, 0, nf - 1).clamp_max(0.)) /
                     _vol[a].narrow(d.dim, _ng - _fo, nf - 1);
      auto content = (_ybar[ICY + s] + e[ICY + s])
                         .narrow(-1, c.il(), ni)
                         .narrow(d.dim, _ng, nf - 1)
                         .clamp_min(0.);
      auto alpha = torch::where(outflow > content,
                                content / outflow.clamp_min(1e-300),
                                torch::ones_like(content));
      auto one = torch::ones_like(alpha.narrow(d.dim, 0, 1));
      auto pad = torch::cat({one, alpha, one}, d.dim);  // cell m -> pad m + 1
      auto scale = torch::where(donor_left, pad.narrow(d.dim, 0, nf),
                                pad.narrow(d.dim, 1, nf));
      F = F * scale;
      ff[ICY + s].narrow(d.dim, _ng, nf).narrow(-1, c.il(), ni).copy_(F);
      e[ICY + s]
          .narrow(-1, c.il(), ni)
          .narrow(d.dim, _ng, nf - 1)
          .sub_(cdt * divergence_(ff[ICY + s], a, _ng));
    }
  }
}

}  // namespace snap
