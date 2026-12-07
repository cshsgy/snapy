#include "column.hpp"

#include <snap/eos/equation_of_state.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/recon/reconstruct.hpp>

#include <limits>

namespace snap::lane_b {
namespace {

using Tensor = torch::Tensor;
using Pair = std::array<Tensor, 2>;
constexpr int radial = 3;

Tensor row_last(const Tensor& t) { return t.permute({1, 2, 3, 0}).contiguous(); }
Tensor row_first(const Tensor& t) { return t.permute({3, 0, 1, 2}).contiguous(); }

Stencil read_stencil(const double* x, int rows) {
  Stencil result;
  for (int i = 0; i < kStencil; ++i) result[i] = x[i * rows];
  return result;
}

template <typename F>
void each_face(FaceGrid g, F body) {
  size_t flat = 0;
  for (int k = 0; k < g.nk; ++k)
    for (int j = 0; j < g.nj; ++j)
      for (int i = 0; i < g.ni; ++i)
        body(flat++, g.first + k * g.sk + j * g.sj + i, i);
}

FaceGrid make_grid(const CoordinateImpl& c) {
  int nk = c.ku() - c.kl() + 1, nj = c.ju() - c.jl() + 1;
  int sj = c.options->nc1(), sk = c.options->nc2() * sj;
  return {nk, nj, c.iu() - c.il() + 2, c.kl() * sk + c.jl() * sj + c.il(), sk, sj};
}

void mirror(Tensor t, int is, int ie, int parity) {
  t.slice(-1, 0, is).copy_(parity * t.slice(-1, is, 2 * is).flip(-1));
  t.slice(-1, ie).copy_(parity * t.slice(-1, ie - is, ie).flip(-1));
}

void reflect_faces(Pair& states, int is, int ie) {
  states[0].select(-1, is).copy_(states[1].select(-1, is));
  states[0][IVX].select(-1, is).neg_();
  states[1].select(-1, ie).copy_(states[0].select(-1, ie));
  states[1][IVX].select(-1, ie).neg_();
}

}  // namespace

FrozenColumn::FrozenColumn(MeshBlock block, const Tensor& base)
    : block_(std::move(block)), is_(block_->pcoord->il()), ie_(block_->pcoord->iu() + 1),
      rows_(base.size(0)),
      gravity_(block_->phydro->options->grav() ? block_->phydro->options->grav()->grav1() : 0.),
      grid_(make_grid(*block_->pcoord)),
      scan_(block_->pcoord->dx1f, ie_ - 1, false, true, true,
            block_->phydro->options->wb_wall_clamp()),
      donors_(grid_.count()), fan_(grid_.count(), rows_ + 1) {
  const auto& c = *block_->pcoord;
  auto hydro = block_->phydro;
  auto opts = hydro->options;
  auto interp = hydro->precon1->pinterp1;
  const auto& bc = block_->options->bcnames();
  TORCH_CHECK(gravity_ < 0. && opts->grav()->non_hydrostatic() == 1. &&
                  !opts->perturbation_flux() && !hydro->x1_mass_covariance() &&
                  !hydro->conversion4() && c.options->type() == "gnomonic-equiangle" &&
                  block_->get_layout()->options->nb(1) == 1 &&
                  scan_.grid() == kX1RefUniform && interp->options->type() == "weno5" &&
                  hydro->precon1->options->shock() && bc.size() >= 2 &&
                  bc[0] == "reflecting_inner" && bc[1] == "reflecting_outer",
              "separate vertical probe requires Jupiter's uniform, full reflecting x1 column");
  const double g = -gravity_;
  X1Reference reference;
  auto ref = reference.evaluate(
      {&c, &block_->policy, true, true, opts->wb_wall_clamp(), {true, true},
       2, "weno5", interp->has_x1_coeffs()}, {base, {}, {}, {}, {}, {}}, g, nullptr);
  TORCH_CHECK(ref.psf_lo.min().item<double>() > std::numeric_limits<double>::min(),
              "clipped reference pressure is outside the timing probe's linear scan");
  cell_density_ratio_ = ref.dref / ref.pref;
  face_density_ratio_ = ref.dsf_lr / ref.psf_lo;
  inverse_sound_square_ = hydro->peos->sound_speed(base).square().reciprocal();
  auto top_p = base[IPR].slice(-1, ie_ - 1, ie_);
  auto top_rho = base[IDN].slice(-1, ie_ - 1, ie_);
  auto h = 0.5 * g * c.dx1f[ie_ - 1];
  auto anchor = (-h * top_rho / top_p).exp();
  anchor_p_ = anchor * (1. + h * top_rho / top_p);
  anchor_rho_ = -h * anchor;
  area_ = c.face_area1().slice(-1, 0, base.size(-1));
  volume_ = c.cell_volume().slice(-1, is_, ie_);
  pe_ = corrected_pe_factors(X1GridKey(c.x1f, c.x1v, is_, ie_, is_, ie_,
                                      gravity_, X1Measure::radial_mid));

  auto residual = base.clone();
  residual[IDN].sub_(ref.dref);
  residual[IPR].sub_(ref.pref);
  mirror(residual[IDN], is_, ie_, 1);
  mirror(residual[IPR], is_, ie_, 1);
  auto cells = row_last(residual).cpu();
  auto background_rho = row_last(ref.dsf_lr).cpu();
  auto background_p = ref.psf_lo.contiguous().cpu();
  auto cell_rho = base[IDN].contiguous().cpu();
  Pair states, masks;
  for (int side = 0; side < 2; ++side) {
    auto coeff = (side == 0 ? (interp->has_x1_coeffs() ? interp->cp_x1 : interp->cp)
                            : (interp->has_x1_coeffs() ? interp->cm_x1 : interp->cm))
                     .contiguous().cpu();
    auto face = torch::zeros_like(cells);
    auto shape = cells.sizes().vec();
    shape.back() = 2;  // density and pressure fallback masks
    auto mask = torch::ones(shape, cells.options().dtype(torch::kBool));
    each_face(grid_, [&](size_t f, int at, int i) {
      int first = at + side - 3;
      const int table_row = interp->has_x1_coeffs() ? is_ + i + side - 3 : 0;
      const auto* table = coeff.data_ptr<double>() + table_row * 48;
      for (int row = 0; row < rows_; ++row) {
        auto reconstruction = freeze_weno(
            read_stencil(cells.data_ptr<double>() + first * rows_ + row, rows_),
            table, interp->options->scale());
        if (row == IPR) {
          auto p = background_p.data_ptr<double>()[at];
          reconstruction.value += p;
          if (reconstruction.value <= 0.) {
            mask.data_ptr<bool>()[2 * at + 1] = false;
            reconstruction.value = p;
          }
        } else if (row == IDN) {
          reconstruction.value += background_rho.data_ptr<double>()[2 * at + side];
          if (reconstruction.value <= 0.) {
            mask.data_ptr<bool>()[2 * at] = false;
            reconstruction.value = cell_rho.data_ptr<double>()[at + side - 1];
          }
        } else if (row >= ICY && opts->eos()->limiter()) {
          reconstruction.value = std::max(0., reconstruction.value);
        }
        face.data_ptr<double>()[at * rows_ + row] = reconstruction.value;
        if (row < kPrimitiveRows) donors_[f][side][row] = reconstruction.tangent;
      }
    });
    states[side] = row_first(face).to(base.device());
    masks[side] = row_first(mask).to(base.device());
  }
  keep_anomaly_ = torch::stack({masks[0], masks[1]});
  reflect_faces(states, is_, ie_);
  auto eos_faces = [&](const Tensor& state) {
    auto [e, gamma, sound] = hydro->peos->energy_gamma_sound_speed(state);
    return std::array<Tensor, 3>{e.contiguous().cpu(), gamma.contiguous().cpu(),
                                 sound.contiguous().cpu()};
  };
  auto thermo_l = eos_faces(states[0]), thermo_r = eos_faces(states[1]);
  to_face_frame_(c, radial, states[0], states[1]);
  auto extend = [](const Tensor& t) {
    return row_last(torch::cat({t, torch::zeros_like(t.slice(0, 0, 1))})).cpu();
  };
  auto left = extend(states[0]), right = extend(states[1]);
  std::vector<Tangent> work(3 * (rows_ + 1));
  each_face(grid_, [&](size_t f, int i, int) {
    auto get = [i](const auto& t) {
      return FaceThermo{t[0].template data_ptr<double>()[i],
                        t[1].template data_ptr<double>()[i],
                        t[2].template data_ptr<double>()[i]};
    };
    fan_.build(f, left.data_ptr<double>() + i * (rows_ + 1),
               right.data_ptr<double>() + i * (rows_ + 1),
               get(thermo_l), get(thermo_r), radial, work, true);
  });
  if (base.is_cuda()) {
    static_assert(sizeof(Donors) == 2 * kPrimitiveRows * kStencil * sizeof(double));
    const auto host = torch::TensorOptions().dtype(torch::kFloat64);
    device_donors_ = torch::from_blob(donors_.data(), {int64_t(grid_.count()) * 2 * kPrimitiveRows * kStencil},
                                      host).to(base.device());
    device_fan_ = torch::from_blob(fan_.coefficients(), {fan_.coefficient_count()},
                                  host).to(base.device());
    std::vector<Donors>().swap(donors_);
    fan_.release();
  }
}

torch::Tensor FrozenColumn::horizontal_interior(Tensor t) const {
  auto& c = *block_->pcoord;
  return t.slice(-3, c.kl(), c.ku() + 1).slice(-2, c.jl(), c.ju() + 1);
}

torch::Tensor FrozenColumn::apply(const Tensor& direction) const {
  const auto& c = *block_->pcoord;
  auto p = direction[IPR];
  auto rho = inverse_sound_square_ * p;
  auto anchor = anchor_p_ * p.slice(-1, ie_ - 1, ie_) +
                 anchor_rho_ * rho.slice(-1, ie_ - 1, ie_);
  auto [face_ref, high_ref] = scan_.scan_pressure(rho, -gravity_, anchor);
  auto cell_ref = 0.5 * (face_ref + high_ref);
  auto residual = torch::zeros_like(direction);
  residual[IPR].copy_(p - cell_ref);
  residual[IDN].copy_(rho - cell_density_ratio_ * cell_ref);
  residual[IVX].copy_(direction[IVX]);
  for (int row : {IDN, IPR}) mirror(residual[row], is_, ie_, 1);
  mirror(residual[IVX], is_, ie_, -1);
  auto in = row_last(residual);
  Pair states;
  for (int side = 0; side < 2; ++side) {
    auto face = torch::zeros_like(in);
#ifdef USE_CUDA
    if (in.is_cuda()) {
      cuda_donors(in, device_donors_, face, grid_, radial, side);
    } else
#endif
    each_face(grid_, [&](size_t f, int at, int) {
      const auto* src = in.data_ptr<double>() + (at + side - 3) * rows_;
      auto* dst = face.data_ptr<double>() + at * rows_;
      for (int row = 0; row < kPrimitiveRows; ++row)
        dst[row] = apply_donor(donors_[f][side][row], read_stencil(src + row, rows_));
    });
    auto w = row_first(face);
    w[IPR].copy_(w[IPR] * keep_anomaly_[side][1] + face_ref);
    auto rho_face = w[IDN] + face_density_ratio_[side] * face_ref;
    auto rho_below = torch::cat({rho.slice(-1, 0, 1), rho.slice(-1, 0, -1)}, -1);
    w[IDN].copy_(torch::where(keep_anomaly_[side][0], rho_face,
                              side == 0 ? rho_below : rho));
    states[side] = torch::cat({w, torch::zeros_like(w.slice(0, 0, 1))});
  }
  reflect_faces(states, is_, ie_);
  to_face_frame_(c, radial, states[0], states[1]);
  auto l = row_last(states[0]), r = row_last(states[1]);
  auto out = torch::zeros_like(l);
#ifdef USE_CUDA
  if (l.is_cuda()) {
    cuda_fan(l, r, device_fan_, out, grid_);
  } else
#endif
  each_face(grid_, [&](size_t f, int at, int) {
    const auto offset = at * (rows_ + 1);
    fan_.apply(f, l.data_ptr<double>() + offset, r.data_ptr<double>() + offset,
               out.data_ptr<double>() + offset);
  });
  auto rows = row_first(out);
  auto flux = rows.slice(0, 0, rows_);
  to_global_frame_(c, radial, flux);
  for (int wall : {is_, ie_}) {
    auto normal = flux[IVX].select(-1, wall).clone();
    flux.select(-1, wall).zero_();
    flux[IVX].select(-1, wall).copy_(normal);
  }
  auto diff = [&](const Tensor& x) {
    return c.x1_face_difference(x, area_) / volume_;
  };
  auto tendency = -diff(flux);
  auto dp_star = rows[rows_];
  tendency[IVX].add_(diff(dp_star) -
        (dp_star.slice(-1, is_ + 1, ie_ + 1) - dp_star.slice(-1, is_, ie_)) /
            c.dx1f.slice(0, is_, ie_) + gravity_ * rho.slice(-1, is_, ie_));
  auto mass_flux = flux[IDN] + flux.slice(0, ICY).sum(0);
  tendency[IPR].add_(gravity_work_from_face_mass(
      area_ * mass_flux, c.x1f, c.x1v, c.cell_volume(), is_, ie_, gravity_));
  tendency[IPR].add_(pe_(-diff(mass_flux)));
  return horizontal_interior(tendency).contiguous();
}

size_t FrozenColumn::coefficient_bytes() const {
  auto bytes = device_fan_.defined() ? device_fan_.nbytes() + device_donors_.nbytes()
                                    : fan_.bytes() + donors_.capacity() * sizeof(Donors);
  for (const auto& t : {inverse_sound_square_, anchor_p_, anchor_rho_,
                        cell_density_ratio_, face_density_ratio_, keep_anomaly_})
    bytes += t.nbytes();
  return bytes;
}

}  // namespace snap::lane_b
