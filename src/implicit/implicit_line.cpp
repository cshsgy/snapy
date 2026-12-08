// The VIC line operator along x2 and x3 (ImplicitHydroImpl::apply_direction):
// the x1 block-tridiagonal correction, run on lines extracted along another
// direction. The kernels are the x1 ones (dir 0), unchanged: each line is
// transposed so its axis is last and its momenta are rotated cyclically, so
// the line-normal momentum sits in the x1 slot.

#include <array>
#include <limits>
#include <string>
#include <vector>

// snap
#include <snap/snap.h>

#include <snap/forcing/forcing.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>

#include "implicit_dispatch.hpp"
#include "implicit_hydro.hpp"

namespace snap {

namespace {

//! the line layout of dir (2 or 3): the permutation of [nvar, nc3, nc2, nc1]
//! that puts the line axis last, of the cell fields [nc3, nc2, nc1], their
//! inverses, and the global momentum rows that become (m1, m2, m3) of the
//! line: the cyclic rotation (m_dir, m_dir+1, m_dir+2), a proper rotation
struct LineLayout {
  std::vector<int64_t> perm, perm3, inv, inv3;
  std::array<int64_t, 3> rot;
};

LineLayout line_layout(int dir) {
  TORCH_CHECK(dir == 2 || dir == 3, "[ImplicitHydro] line dir must be 2 or 3");
  if (dir == 2)  // [nvar, nc3, nc1, nc2]
    return {{0, 1, 3, 2}, {0, 2, 1}, {0, 1, 3, 2}, {0, 2, 1}, {IVY, IVZ, IVX}};
  // [nvar, nc2, nc1, nc3]
  return {{0, 2, 3, 1}, {1, 2, 0}, {0, 3, 1, 2}, {2, 0, 1}, {IVZ, IVX, IVY}};
}

//! the line layout of t ([nvar, nc3, nc2, nc1]): the line axis last and the
//! momenta rotated. Copies only, on t's device: no index tensor is built on
//! the host, so a captured stage uploads nothing (a pageable host-to-device
//! copy synchronises the stream, and inside a CUDA graph capture it fails)
torch::Tensor to_line_layout(torch::Tensor const& t, LineLayout const& L) {
  auto r = t.permute(L.perm);
  auto out = r.contiguous().clone();
  for (int k = 0; k < 3; ++k) out[IVX + k].copy_(r[L.rot[k]]);
  return out;
}

//! the inverse of to_line_layout
torch::Tensor from_line_layout(torch::Tensor const& t, LineLayout const& L) {
  auto r = t.permute(L.inv);
  auto out = r.contiguous().clone();
  for (int k = 0; k < 3; ++k) out[L.rot[k]].copy_(r[IVX + k]);
  return out;
}

}  // namespace

void ImplicitHydroImpl::LineScratch::swap() {
  std::swap(a, a64);
  std::swap(b, b64);
  std::swap(c, c64);
  std::swap(delta, delta64);
  std::swap(du0, du064);
  std::swap(corr, corr64);
  std::swap(mass_corr, mass_corr64);
  std::swap(stage_status, stage_status64);
}

std::pair<bool, int> ImplicitHydroImpl::line_topology(int dir) const {
  auto const& lo = phydro->pmb->options->layout();
  if (!lo) return {false, 1};
  // the layout's x2 is its X axis (px, periodic_x), x3 its Y (py, periodic_y)
  bool periodic = dir == 2 ? lo->periodic_x() : lo->periodic_y();
  return {periodic, lo->nb(dir)};
}

void ImplicitHydroImpl::check_line_extent(int dir) const {
  TORCH_CHECK(dir >= 1 && dir <= 3, "[ImplicitHydro] dir must be 1, 2 or 3");
  auto const& mo = phydro->pmb->options;
  if (dir == 1) {
    // Implicit x1 solve has no cross-rank coupling, so nb1 > 1 would silently
    // solve each rank's own sub-column. Full column <=> both x1 faces
    // physical.
    TORCH_CHECK(
        mo->is_physical_boundary(0, 0, -1) && mo->is_physical_boundary(0, 0, 1),
        "[Hydro] implicit scheme requires nb1 = 1 (no x1 "
        "decomposition): the vertical solve has no cross-rank "
        "coupling.");
    return;
  }
  // x2 / x3: the geometry is Cartesian only: no line crosses a cubed-sphere
  // panel seam, and the frame and metric terms of curvilinear lines are not
  // built. A periodic line must lie in one block, where it is solved
  // cyclically (task c2); a periodic line split over blocks would need a
  // distributed (PCR / Schur) solve, which is deferred, and is refused here
  // rather than solved with lagged faces. A non-periodic line keeps (c)'s
  // treatment: walls at physical ends, lagged inter-block faces
  auto pcoord = phydro->pmb->pcoord;
  auto [periodic, nb] = line_topology(dir);
  TORCH_CHECK(!periodic || nb == 1, "[ImplicitHydro] implicit direction ", dir,
              ": the periodic x", dir, " line is split over nb", dir, " = ", nb,
              " blocks; a periodic VIC line must lie in one block (cyclic "
              "solve). A distributed (PCR / Schur) line solve is not "
              "implemented: use nb",
              dir, " = 1 or drop ", dir, " from implicit-directions");
  TORCH_CHECK(pcoord->options->type() == "cartesian",
              "[ImplicitHydro] implicit-directions 2 and 3 need Cartesian "
              "geometry (no VIC lines across cubed-sphere panel seams), got ",
              pcoord->options->type());
  TORCH_CHECK(!phydro->pmb->eb_geometry(),
              "[ImplicitHydro] implicit-directions 2 and 3 do not support "
              "embedded boundaries");
  int n = dir == 2 ? pcoord->options->nx2() : pcoord->options->nx3();
  TORCH_CHECK(n > 1, "[ImplicitHydro] implicit direction ", dir,
              " needs more than one cell along x", dir);
}

void ImplicitHydroImpl::ensure_line_(int dir, LineScratch& L,
                                     at::IntArrayRef lshape,
                                     torch::TensorOptions const& wopts) {
  auto pcoord = phydro->pmb->pcoord;
  int m = options->size();
  // interior extents of the line layout: the two column axes and the line
  int64_t no = 0, nm = 0, nl = 0;
  if (dir == 2) {  // [nvar, nc3, nc1, nc2]
    no = pcoord->options->nx3();
    nm = pcoord->options->nx1();
    nl = pcoord->options->nx2();
  } else {  // dir 3: [nvar, nc2, nc1, nc3]
    no = pcoord->options->nx2();
    nm = pcoord->options->nx1();
    nl = pcoord->options->nx3();
  }
  auto abc = std::vector<int64_t>{1, no, nm, nl * m * m};
  auto dshape = std::vector<int64_t>{1, no, nm, nl * m};
  auto full = lshape.vec();
  auto st = std::vector<int64_t>{lshape[1], lshape[2]};
  auto fit = [&](torch::Tensor& t, std::vector<int64_t> const& shape,
                 torch::TensorOptions const& o) {
    if (!t.defined() || t.sizes().vec() != shape || t.dtype() != o.dtype() ||
        t.device() != o.device())
      t = torch::empty(shape, o);
  };
  fit(L.a, abc, wopts);
  fit(L.b, abc, wopts);
  fit(L.c, abc, wopts);
  fit(L.delta, dshape, wopts);
  fit(L.du0, full, wopts);
  fit(L.corr, full, wopts);
  fit(L.mass_corr, full, wopts);
  fit(L.stage_status, st, wopts);
  auto i32 = wopts.dtype(torch::kInt32);
  if (!L.status.defined() || L.status.sizes().vec() != st)
    L.status = torch::zeros(st, i32);
  else if (L.status.device() != wopts.device())
    L.status = L.status.to(i32);
  auto b8 = wopts.dtype(torch::kBool);
  if (!L.stage_failed.defined() || L.stage_failed.sizes().vec() != st ||
      L.stage_failed.device() != wopts.device())
    L.stage_failed = torch::zeros(st, b8);
}

torch::Tensor ImplicitHydroImpl::apply_direction(
    int dir, torch::Tensor du, torch::Tensor w, torch::Tensor gamma, StepDt dt,
    FluxRegister* reg, StepDt post_dt, torch::Tensor const& retry) {
  if (dir == 1) return forward_stage(du, w, gamma, dt, reg, post_dt, retry);
  return forward_line_(dir, du, w, gamma, dt, reg, post_dt, retry);
}

torch::Tensor ImplicitHydroImpl::forward_line_(
    int dir, torch::Tensor du, torch::Tensor w, torch::Tensor gamma, StepDt dt,
    FluxRegister* reg, StepDt post_dt, torch::Tensor const& retry) {
  check_line_extent(dir);
  auto pcoord = phydro->pmb->pcoord;
  auto const& mo = phydro->pmb->options;
  auto lay = line_layout(dir);
  auto& L = _line[dir - 2];
  int64_t nvar = du.size(0);
  auto to_line = [&](torch::Tensor const& t) { return to_line_layout(t, lay); };
  auto from_line = [&](torch::Tensor const& t) {
    return from_line_layout(t, lay);
  };
  auto cells_to_line = [&](torch::Tensor const& t) {
    return t.permute(lay.perm3).contiguous();
  };

  // the line's interior: [outer, inner, line] = (k, i, j) for dir 2 and
  // (j, i, k) for dir 3
  int ol = dir == 2 ? pcoord->kl() : pcoord->jl();
  int ou = dir == 2 ? pcoord->ku() : pcoord->ju();
  int ml = pcoord->il(), mu = pcoord->iu();
  int ll = dir == 2 ? pcoord->jl() : pcoord->kl();
  int lu = dir == 2 ? pcoord->ju() : pcoord->ku();
  using namespace torch::indexing;
  std::vector<TensorIndex> interior = {Slice(), Slice(ol, ou + 1),
                                       Slice(ml, mu + 1), Slice(ll, lu + 1)};
  std::vector<TensorIndex> interior3(interior.begin() + 1, interior.end());

  struct Swap {  // the FP64 stage's scratch for this call only
    LineScratch* L;
    bool on;
    ~Swap() {
      if (on) L->swap();
    }
  } swap{&L, retry.defined()};
  if (swap.on) L.swap();

  auto du_l = to_line(du);
  auto w_l = to_line(w);
  // a copy (a permute of a size-1 axis can stay a view of gamma)
  auto gamma_l = cells_to_line(gamma).clone();
  ensure_line_(dir, L, du_l.sizes(), w.options());
  L.du0.copy_(du_l);
  L.mass_corr.zero_();

  // a periodic line in one block (check_line_extent refuses a split one):
  // the cyclic solve. Its ends couple through their periodic images, which
  // the line copies hold in their ghost cells (the assembly reads the first
  // ghost on each side); du's ghosts are restored before the copy back
  bool cyclic = line_topology(dir).first;
  if (cyclic) {
    int ng = ll;  // the ghost cells below the line
    for (auto* t : {&du_l, &w_l, &gamma_l})
      for (int g = 1; g <= ng; ++g) {
        t->select(-1, ll - g).copy_(t->select(-1, lu + 1 - g));
        t->select(-1, lu + g).copy_(t->select(-1, ll + g - 1));
      }
  }

  if (retry.defined())
    L.stage_status.copy_(torch::where(retry, 0., double(kVicSkipColumn)));
  else
    L.stage_status.zero_();
  auto status_in = L.stage_status.slice(0, ol, ou + 1).slice(1, ml, mu + 1);
  auto per_column = [&](torch::Tensor const& t) {
    return t.unsqueeze(0).unsqueeze(-1).expand(du_l.index(interior).sizes());
  };

  // the geometry along the line: face areas, volumes and the gravity-work
  // face weights (GravityWork's form, along x_dir)
  auto opts = w.options();
  auto area_geom =
      cells_to_line(dir == 2 ? pcoord->face_area2() : pcoord->face_area3())
          .to(opts);
  auto volume = cells_to_line(pcoord->cell_volume()).to(opts);
  auto area = area_geom.clone();
  // a non-periodic line end at an inter-block face: no implicit increment
  // there (the explicit, lagged face flux stays), so the face drops out of
  // the line's operator; a physical end is a wall, as the x1 column's. A
  // cyclic line keeps both end faces: they are one face, coupled by the
  // cyclic solve
  bool phys_lo = dir == 2 ? mo->is_physical_boundary(0, -1, 0)
                          : mo->is_physical_boundary(-1, 0, 0);
  bool phys_hi = dir == 2 ? mo->is_physical_boundary(0, 1, 0)
                          : mo->is_physical_boundary(1, 0, 0);
  if (!cyclic && !phys_lo) area.select(-1, ll).zero_();
  if (!cyclic && !phys_hi) area.select(-1, lu + 1).zero_();
  int ncl = du_l.size(-1);
  auto xf = (dir == 2 ? pcoord->x2f : pcoord->x3f).to(opts);
  auto xv = (dir == 2 ? pcoord->x2v : pcoord->x3v).to(opts);
  auto face_lo =
      (.5 * area.narrow(-1, 0, ncl) * (xv - xf.narrow(0, 0, ncl)) / volume)
          .unsqueeze(0)
          .contiguous();
  auto face_hi =
      (.5 * area.narrow(-1, 1, ncl) * (xf.narrow(0, 1, ncl) - xv) / volume)
          .unsqueeze(0)
          .contiguous();
  double grav = 0.;
  if (auto g = phydro->options->grav())
    grav = dir == 2 ? g->grav2() : g->grav3();

  auto iter = [&]() {
    at::TensorIteratorConfig cfg;
    cfg.resize_outputs(false)
        .check_all_same_dtype(true)
        .declare_static_shape(du_l.index(interior).sizes(),
                              /*squash_dims=*/{0, 3})
        .add_owned_output(du_l.index(interior))
        .add_owned_output(L.mass_corr.index(interior))
        .add_owned_input(w_l.index(interior))
        .add_owned_input(gamma_l.unsqueeze(0).index(interior))
        .add_owned_input(area.unsqueeze(0).index(interior))
        .add_owned_input(volume.unsqueeze(0).index(interior))
        .add_input(L.a)
        .add_input(L.b)
        .add_input(L.c)
        .add_input(L.delta)
        .add_owned_input(face_lo.index(interior))
        .add_owned_input(face_hi.index(interior))
        .add_owned_input(per_column(status_in));
    return cfg.build();
  }();

  auto stage = [&](VicStage s) {
    VicParams prm;
    prm.stage = s;
    prm.n = options->size();
    if (dt.on_device()) {
      TORCH_CHECK(dt.tensor().device() == du.device(),
                  "[ImplicitHydro] the device dt is not on the solve's device");
      prm.dt_device = dt.tensor().data_ptr<double>();
    } else {
      prm.dt = dt.value();
    }
    prm.grav = grav;
    prm.dir = 0;  // the rotated line: its normal momentum is in the x1 slot
    prm.periodic = cyclic;
    return prm;
  };
  auto dev = du.device().type();
  at::native::vic_stage(dev, iter, stage(VicStage::assemble));
  if (_assemble_only) {  // line_system(): the assembled blocks, du untouched
    _line_system = {L.a.clone(), L.b.clone(), L.c.clone(), L.delta.clone()};
    return torch::Tensor();
  }
  at::native::vic_stage(dev, iter, stage(VicStage::solve));
  at::native::vic_stage(dev, iter, stage(VicStage::redistribute));
  if (cyclic) {
    // the seam transfer sits in the slot below the first cell; the face above
    // the last cell is the same face (the clamp meter reads both)
    L.mass_corr.select(-1, lu + 1).copy_(L.mass_corr.select(-1, ll));
    // du's own ghosts, as they came in
    du_l.narrow(-1, 0, ll).copy_(L.du0.narrow(-1, 0, ll));
    du_l.narrow(-1, lu + 1, ncl - lu - 1)
        .copy_(L.du0.narrow(-1, lu + 1, ncl - lu - 1));
  }

  L.corr.copy_(du_l);
  L.corr.sub_(L.du0);

  // the result check and the per-line undo, as the x1 columns'
  auto bad = [&](torch::Tensor const& t) {
    return torch::isfinite(t.index(interior)).logical_not().any(0).any(-1);
  };
  auto result_bad = bad(du_l) | bad(L.mass_corr) | bad(L.corr);
  status_in.copy_(torch::where(
      result_bad,
      (status_in.to(torch::kInt32) | kVicResultNonfinite).to(w.options()),
      status_in));
  auto sbits = L.stage_status.to(torch::kInt32);
  auto failed = (sbits & kVicFailBits) != 0;
  auto drop = failed | ((sbits & kVicSkipColumn) != 0);
  auto drop3 = drop.unsqueeze(-1);
  du_l.copy_(torch::where(drop3, L.du0, du_l));
  L.corr.masked_fill_(drop3, 0.);
  L.mass_corr.masked_fill_(drop3, 0.);

  // the meters, over the kept lines: the telescoping identity of the moved
  // total mass and the dry-gas clamp flag (as the x1 columns')
  {
    int nyc = nvar - ICY;
    auto cell = nyc > 0 ? L.mass_corr[IDN].clone() : L.mass_corr[IDN];
    for (int n = 0; n < nyc; ++n) cell += L.mass_corr[ICY + n];
    auto M = L.mass_corr[IVX];
    auto Ml = M.slice(-1, ll, lu + 1);
    auto Mu = M.slice(-1, ll + 1, lu + 2);
    auto lhs = (cell * volume).slice(-1, ll, lu + 1);
    const double floor = Ml.scalar_type() == torch::kFloat32
                             ? std::numeric_limits<float>::min()
                             : 1.e-300;
    auto scale = torch::maximum(Ml.abs(), Mu.abs()).clamp_min(floor);
    auto clamp_next = torch::maximum(
        _clamp_residual, ((lhs - (Ml - Mu)).abs() / scale).max().detach());
    auto dry_next =
        torch::maximum(_dry_clamp_step, L.mass_corr[IPR].max().detach());
    _clamp_residual.copy_(clamp_next);
    _dry_clamp_step.copy_(dry_next);
  }

  if (retry.defined()) {
    auto fp64 = torch::where(failed, (sbits | kVicFp64Failed) & ~kVicSkipColumn,
                             torch::zeros_like(sbits)) |
                kVicFp64Retried;
    L.status.bitwise_or_(torch::where(retry, fp64, torch::zeros_like(sbits)));
  } else {
    L.status.bitwise_or_(sbits);
    L.stage_failed.copy_(failed);
  }

  // back to the global layout and frame, in place
  du.copy_(from_line(du_l));
  L.corr_global = from_line(L.corr);
  L.mass_corr_global = L.mass_corr.permute(lay.inv).contiguous();

  // the face transfers along x_dir into total(dir). The face transfer below
  // cell i is the prefix sum M_i = -sum_{i' < i} V corr from the line's lower
  // end, posted as M / (A post_dt) for the rows the correction moves only
  // between cells of the line: mass and species always (the redistribution
  // closes both ends), and, when neither end is a wall, the momenta and
  // (without gravity along the line) energy, whose transfer through a lagged
  // end is zero. At a wall the linearised mirror face carries a momentum and
  // energy increment (the wall pressure work), so those rows, and the
  // gravity sources, are booked as a cell amount ("vic.cell.x2", "x3")
  bool post = reg != nullptr && (post_dt.on_device() || post_dt.value() > 0.) &&
              reg->total(dir).defined();
  if (post) {
    auto ok = [&](torch::Tensor const& t, torch::Tensor const& mask) {
      return torch::where(mask, torch::full({}, -0., t.options()), t);
    };
    auto T = (L.corr * volume).index(interior);
    auto M = torch::zeros_like(L.corr);
    M.index(interior).copy_(torch::zeros_like(T));
    M.slice(1, ol, ou + 1)
        .slice(2, ml, mu + 1)
        .slice(3, ll + 1, lu + 2)
        .copy_(-T.cumsum(-1));
    auto kdt = area_geom.narrow(-1, 0, ncl) * post_dt;
    auto flux = from_line(M / kdt);
    // a cyclic line's transfers telescope too: the prefix sum starts at its
    // first face with zero, which fixes the one free constant of a periodic
    // line's face transfers (the cell changes do not depend on it)
    bool closed = !phys_lo && !phys_hi;
    std::vector<int> face_rows = {IDN};
    if (closed)
      for (int k = 0; k < 3; ++k) face_rows.push_back(lay.rot[k]);
    if (closed && grav == 0.) face_rows.push_back(IPR);
    for (int n = ICY; n < nvar; ++n) face_rows.push_back(n);
    // the posted rows, stacked on the device (no host index tensor)
    std::vector<torch::Tensor> picked;
    for (int n : face_rows) picked.push_back(flux[n]);
    auto dropg = drop.unsqueeze(-1)
                     .expand({drop.size(0), drop.size(1), ncl})
                     .permute(lay.inv3)
                     .unsqueeze(0);
    reg->add(dir, "vic.flux", face_rows,
             ok(torch::stack(picked), dropg).to(reg->total(dir).options()));
    // every row not posted as a face transfer
    auto cell = L.corr_global.clone();
    for (int n : face_rows) cell[n].zero_();
    auto in = [&](torch::Tensor t) {
      return t.slice(-3, pcoord->kl(), pcoord->ku() + 1)
          .slice(-2, pcoord->jl(), pcoord->ju() + 1)
          .slice(-1, pcoord->il(), pcoord->iu() + 1);
    };
    auto vol_g = pcoord->cell_volume().to(opts);
    reg->cell_amount(dir == 2 ? "vic.cell.x2" : "vic.cell.x3", in(cell * vol_g),
                     reg->weight2(), AmountKind::cell_source);
  }
  return L.corr_global;
}

std::vector<torch::Tensor> ImplicitHydroImpl::line_system(int dir,
                                                          torch::Tensor du,
                                                          torch::Tensor w,
                                                          torch::Tensor gamma,
                                                          StepDt dt) {
  TORCH_CHECK(dir == 2 || dir == 3, "[ImplicitHydro] line_system: dir 2, 3");
  struct Flag {
    bool& f;
    ~Flag() { f = false; }
  } flag{_assemble_only};
  _assemble_only = true;
  forward_line_(dir, du, w, gamma, dt, nullptr, 0., {});
  return _line_system;
}

torch::Tensor ImplicitHydroImpl::line_solution(int dir) const {
  return _line[dir - 2].delta;
}

torch::Tensor ImplicitHydroImpl::stage_failed(int dir) const {
  if (dir == 1) return _stage_failed;
  return _line[dir - 2].stage_failed;
}

torch::Tensor ImplicitHydroImpl::merge_fp64(int dir,
                                            torch::Tensor const& retry) {
  if (dir == 1) return merge_fp64(retry);
  auto& L = _line[dir - 2];
  auto lay = line_layout(dir);
  auto r = retry.unsqueeze(-1);
  L.corr.copy_(torch::where(r, L.corr64.to(L.corr.scalar_type()), L.corr));
  L.mass_corr.copy_(torch::where(r, L.mass_corr64.to(L.mass_corr.scalar_type()),
                                 L.mass_corr));
  L.corr_global = from_line_layout(L.corr, lay);
  L.mass_corr_global = L.mass_corr.permute(lay.inv).contiguous();
  return L.corr_global;
}

void ImplicitHydroImpl::count_fp64_columns(int dir,
                                           torch::Tensor const& retry) {
  (void)dir;
  _fp64_fallbacks.add_(retry.sum().to(_fp64_fallbacks.device()));
}

torch::Tensor ImplicitHydroImpl::line_mask_to_cells(
    int dir, torch::Tensor const& lines) const {
  if (dir == 1) {
    auto nc1 = phydro->pmb->pcoord->options->nc1();
    return lines.unsqueeze(-1).expand({lines.size(0), lines.size(1), nc1});
  }
  auto lay = line_layout(dir);
  auto pc = phydro->pmb->pcoord;
  int64_t ncl = dir == 2 ? pc->options->nc2() : pc->options->nc3();
  return lines.unsqueeze(-1)
      .expand({lines.size(0), lines.size(1), ncl})
      .permute(lay.inv3);
}

torch::Tensor ImplicitHydroImpl::correction(int dir) const {
  if (dir == 1) return _corr;
  return _line[dir - 2].corr_global;
}

torch::Tensor ImplicitHydroImpl::mass_correction(int dir) const {
  if (dir == 1) return _mass_corr;
  return _line[dir - 2].mass_corr_global;
}

}  // namespace snap
