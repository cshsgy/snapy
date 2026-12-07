#include "sphere.hpp"

#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/eos/equation_of_state.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/layout/seam_register.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/recon/reconstruct.hpp>

namespace snap::lane_b {
namespace {

using LR = std::array<torch::Tensor, 2>;
using Axes = std::array<LR, 2>;
constexpr std::array<int, 2> kDims{2, 1};
constexpr int kHaloTag = 23;
constexpr int kFaceTag = 24;
constexpr int kOwnerTag = 0x7798;

struct Grid {
  explicit Grid(CoordinateImpl const& c)
      : lo{c.kl(), c.jl(), c.il()}, hi{c.ku() + 1, c.ju() + 1, c.iu() + 1},
        strides{c.options->nc2() * c.options->nc1(), c.options->nc1(), 1} {}
  int lo[3], hi[3], strides[3];

  size_t count(int dim) const {
    return (hi[0] - lo[0] + int(dim == 1)) *
           (hi[1] - lo[1] + int(dim == 2)) * (hi[2] - lo[2]);
  }

  FaceGrid layout(int dim) const {
    return {hi[0] - lo[0] + int(dim == 1), hi[1] - lo[1] + int(dim == 2),
            hi[2] - lo[2], lo[0] * strides[0] + lo[1] * strides[1] + lo[2],
            strides[0], strides[1]};
  }

  template <typename Body>
  void for_faces(int dim, Body body) const {
    size_t f = 0;
    for (int k = lo[0]; k < hi[0] + int(dim == 1); ++k)
      for (int j = lo[1]; j < hi[1] + int(dim == 2); ++j)
        for (int i = lo[2]; i < hi[2]; ++i)
          body(f++, k * strides[0] + j * strides[1] + i, strides[dim - 1]);
  }
};

torch::Tensor row_last(torch::Tensor const& t) {
  return t.permute({1, 2, 3, 0}).contiguous();
}

torch::Tensor row_first(torch::Tensor const& t) {
  return t.permute({3, 0, 1, 2}).contiguous();
}

Stencil window(const double* src, int rows, int stencil_stride) {
  Stencil row;
  for (int i = 0; i < kStencil; ++i) row[i] = src[i * stencil_stride * rows];
  return row;
}

void exchange_halo(Mesh mesh, std::vector<torch::Tensor>& projected) {
  MeshVariables vars(projected.size());
  for (size_t b = 0; b < vars.size(); ++b) vars[b]["hydro_w"] = projected[b];
  mesh->exchange(vars, SyncOptions().type(kPrimitive).interpolate(true).phyid(kHaloTag));
}

// Post x2 and x3 before waiting: a panel edge can join different directions.
void exchange_faces(Mesh mesh, std::vector<Axes>& states) {
  mesh->run_block_jobs([&](size_t b) {
    std::array<Variables, 2> rows;
    std::array<std::vector<CommWorkPtr>, 2> work;
    auto& block = *mesh->blocks[b];
    const auto seam = SyncOptions().type(kPrimitive).cross_panel_only(true)
                          .interpolate(false).phyid(kFaceTag);
    for (int axis = 0; axis < 2; ++axis) {
      rows[axis] = {{"hydro_wl:+", states[b][axis][0]},
                    {"hydro_wr:-", states[b][axis][1]}};
      block.begin_exchange(rows[axis], SyncOptions(seam).dim(kDims[axis]));
    }
    for (int axis = 0; axis < 2; ++axis)
      block.launch_exchange(SyncOptions(seam).dim(kDims[axis]), work[axis]);
    for (int axis = 0; axis < 2; ++axis)
      block.finalize_exchange(rows[axis], SyncOptions(seam).dim(kDims[axis]), work[axis]);
  });
}

}  // namespace

FrozenSphere::FrozenSphere(Mesh mesh, const std::vector<torch::Tensor>& base)
    : mesh_(std::move(mesh)), blocks_(base.size()) {
  TORCH_CHECK(base.size() == mesh_->blocks.size(), "one state per local block");
  std::vector<torch::Tensor> background;
  for (auto& w : base) {
    TORCH_CHECK((w.is_cpu() || w.is_cuda()) && w.scalar_type() == torch::kFloat64,
                "prototype requires FP64 CPU or CUDA primitive state");
#ifndef USE_CUDA
    TORCH_CHECK(w.is_cpu(), "lane B was built without CUDA");
#endif
    background.push_back(w.clone());
  }
  exchange_halo(mesh_, background);

  std::vector<Axes> states(base.size());
  mesh_->run_block_jobs([&](size_t b) {
    auto block = mesh_->blocks[b];
    const auto& w = background[b];
    auto& cache = blocks_[b];
    cache.base = w;
    auto eos = block->phydro->peos;
    cache.inverse_sound_square = eos->sound_speed(w).square().reciprocal();
    const auto opt = block->phydro->precon23->options;
    TORCH_CHECK(opt->interp()->type() == "weno5" && opt->shock() &&
                !block->phydro->conversion4() && block->options->layout()->is_cubed_sphere() &&
                block->options->layout()->px() == 1 && block->options->layout()->py() == 1,
                "expected Jupiter WENO5 shock mode, co2 and one block per panel");
    const Grid grid(*block->pcoord);
    const int rows = w.size(0);
    // Build the same branch factors as the CPU reference. GPU setups pay
    // for staging and upload once per attempt, never per operator action.
    const auto row_data = row_last(w).cpu();
    for (int axis = 0; axis < 2; ++axis) {
      const int dim = kDims[axis];
      cache.axes[axis] = std::make_unique<Direction>(grid.count(dim), rows);
      auto& donors = cache.axes[axis]->donors;
      for (int side = 0; side < 2; ++side) {
        auto lr = torch::zeros_like(row_data);
        grid.for_faces(dim, [&](size_t f, int idx, int stride) {
          const auto* first = row_data.data_ptr<double>() + (idx + (side - 3) * stride) * rows;
          auto* target = lr.data_ptr<double>() + idx * rows;
          for (int j = 0; j < rows; ++j) {
            auto coeff = freeze_weno(window(first + j, rows, stride),
                                     side == 0, opt->interp()->scale());
            if (eos->options->limiter()) {
              if (j == IDN) floor_row(coeff, eos->options->density_floor());
              if (j == IPR) floor_row(coeff, eos->options->pressure_floor());
              if (j >= ICY) floor_row(coeff, 0.);
            }
            target[j] = coeff.value;
            if (j < kPrimitiveRows) donors[f][side][j] = coeff.tangent;
          }
        });
        states[b][axis][side] = row_first(lr).to(w.device());
      }
    }
  });

  exchange_faces(mesh_, states);

  mesh_->run_block_jobs([&](size_t b) {
    auto block = mesh_->blocks[b];
    const auto& coord = *block->pcoord;
    const Grid grid(coord);
    const int rows = base[b].size(0);
    std::vector<Tangent> work(3 * rows);
    for (int axis = 0; axis < 2; ++axis) {
      auto& [left, right] = states[b][axis];
      const int dim = kDims[axis];
      to_face_frame_(coord, dim, left, right);
      auto l = row_last(left).cpu(), r = row_last(right).cpu();
      auto [el, gl, cl] = block->phydro->peos->energy_gamma_sound_speed(left);
      auto [er, gr, cr] = block->phydro->peos->energy_gamma_sound_speed(right);
      const std::array<torch::Tensor, 6> thermo{
          el.contiguous().cpu(), gl.contiguous().cpu(), cl.contiguous().cpu(),
          er.contiguous().cpu(), gr.contiguous().cpu(), cr.contiguous().cpu()};
      std::array<const double*, 6> value;
      std::transform(thermo.begin(), thermo.end(), value.begin(),
                     [](const torch::Tensor& t) { return t.data_ptr<double>(); });
      grid.for_faces(dim, [&](size_t f, int idx, int) {
        const FaceThermo lt{value[0][idx], value[1][idx], value[2][idx]};
        const FaceThermo rt{value[3][idx], value[4][idx], value[5][idx]};
        auto* wl = l.data_ptr<double>() + idx * rows;
        auto* wr = r.data_ptr<double>() + idx * rows;
        TORCH_CHECK(wl[IDN] > 0 && wr[IDN] > 0 && lt.gamma > 1 && rt.gamma > 1,
                    "nonphysical face after projection/exchange");
        blocks_[b].axes[axis]->fan.build(f, wl, wr, lt, rt, dim, work);
      });
      if (left.is_cuda()) {
        auto& d = *blocks_[b].axes[axis];
        static_assert(sizeof(Donors) == 2 * kPrimitiveRows * kStencil * sizeof(double));
        auto host = torch::TensorOptions().dtype(torch::kFloat64);
        d.device_donors = torch::from_blob(
            d.donors.data(), {static_cast<int64_t>(d.donors.size()) * 2 * kPrimitiveRows * kStencil},
            host).to(left.device());
        d.device_fan = torch::from_blob(
            d.fan.coefficients(), {d.fan.coefficient_count()},
            host).to(left.device());
        std::vector<Donors>().swap(d.donors);
        d.fan.release();
      }
    }
  });
}

std::vector<PanelFlux> FrozenSphere::face_flux(
    const std::vector<torch::Tensor>& direction) {
  TORCH_CHECK(direction.size() == blocks_.size(), "one direction per local block");
  std::vector<torch::Tensor> projected(blocks_.size());
  std::vector<Axes> states(blocks_.size());
  std::vector<PanelFlux> flux(blocks_.size());
  mesh_->run_block_jobs([&](size_t b) {
    auto const& v = direction[b];
    auto const& cache = blocks_[b];
    auto w = torch::zeros_like(cache.base);
    w[IDN].copy_(cache.inverse_sound_square * v[IPR]);
    for (int row : {IVY, IVZ, IPR}) w[row].copy_(v[row]);
    projected[b] = w;
  });
  auto exchanged = [&](const std::string& phase, auto body) {
    if (timing && timing->split_exchange)
      timing->measure(phase, projected.front().device(), body);
    else
      body();
  };
  exchanged("exchange_halo", [&] { exchange_halo(mesh_, projected); });
  mesh_->run_block_jobs([&](size_t b) {
    auto const& w = projected[b];
    auto const& cache = blocks_[b];
    const auto data = row_last(w);
    const int rows = w.size(0);
    const Grid grid(*mesh_->blocks[b]->pcoord);
    for (int axis = 0; axis < 2; ++axis) {
      int dim = kDims[axis];
      for (int side = 0; side < 2; ++side) {
        auto lr = torch::zeros_like(data);
#ifdef USE_CUDA
        if (w.is_cuda()) {
          cuda_donors(data, cache.axes[axis]->device_donors, lr, grid.layout(dim), dim, side);
        } else
#endif
        grid.for_faces(dim, [&](size_t f, int idx, int stride) {
          const auto* first = data.data_ptr<double>() + (idx + (side - 3) * stride) * rows;
          auto* target = lr.data_ptr<double>() + idx * rows;
          const auto& donor = cache.axes[axis]->donors[f][side];
          for (int row = 0; row < kPrimitiveRows; ++row)
            target[row] = apply_donor(donor[row], window(first + row, rows, stride));
        });
        states[b][axis][side] = row_first(lr);
      }
    }
  });
  exchanged("exchange_face_states", [&] { exchange_faces(mesh_, states); });
  mesh_->run_block_jobs([&](size_t b) {
    const auto& coord = *mesh_->blocks[b]->pcoord;
    const auto& cache = blocks_[b];
    const int rows = cache.base.size(0);
    const Grid grid(coord);
    for (int axis = 0; axis < 2; ++axis) {
      const int dim = kDims[axis];
      auto& [left, right] = states[b][axis];
      to_face_frame_(coord, dim, left, right);
      auto l = row_last(left);
      auto r = row_last(right);
      auto output = torch::zeros_like(l);
#ifdef USE_CUDA
      if (l.is_cuda()) {
        cuda_fan(l, r, cache.axes[axis]->device_fan, output, grid.layout(dim));
      } else
#endif
      grid.for_faces(dim, [&](size_t f, int idx, int) {
        cache.axes[axis]->fan.apply(f, l.data_ptr<double>() + idx * rows,
                                   r.data_ptr<double>() + idx * rows,
                                   output.data_ptr<double>() + idx * rows);
      });
      flux[b].rows[axis] = row_first(output);
      to_global_frame_(coord, dim, flux[b].rows[axis]);
    }
  });
  exchanged("exchange_owner", [&] {
    mesh_->run_block_jobs([&](size_t b) {
      reconcile_panel_response(flux[b].rows, mesh_->blocks[b].get(), kOwnerTag);
    });
  });
  return flux;
}

std::vector<torch::Tensor> FrozenSphere::apply(
    const std::vector<torch::Tensor>& direction) {
  auto flux = face_flux(direction);
  std::vector<torch::Tensor> result(blocks_.size());
  mesh_->run_block_jobs([&](size_t b) {
    auto const& c = dynamic_cast<const GnomonicEquiangleImpl&>(*mesh_->blocks[b]->pcoord);
    auto rhs = -c.divergence({}, flux[b].rows[0], flux[b].rows[1]);
    auto pr = direction[b][IPR];
    auto rho = blocks_[b].base[IDN];
    auto drho = blocks_[b].inverse_sound_square * pr;
    auto horizontal_metric = [&](int row, int t, const torch::Tensor& metric) {
      auto v = blocks_[b].base[t];
      auto dv = direction[b][t];
      rhs[row] += metric * (pr + c.sine_cell_kj.square() *
                           (drho * v.square() + 2. * rho * v * dv));
    };
    horizontal_metric(IVY, IVZ, c.x_ov_rD_kji);
    horizontal_metric(IVZ, IVY, c.y_ov_rC_kji);
    auto v2 = blocks_[b].base[IVY], v3 = blocks_[b].base[IVZ];
    auto dv2 = direction[b][IVY], dv3 = direction[b][IVZ];
    auto lower2 = v2 + c.cosine_cell_kj * v3;
    auto lower3 = v3 + c.cosine_cell_kj * v2;
    rhs[IVX] += (drho * (v2 * lower2 + v3 * lower3) +
                 2. * rho * (dv2 * lower2 + dv3 * lower3)) /
                c.x1v.view({1, 1, -1});
    result[b] = std::move(rhs);
  });
  return result;
}

size_t FrozenSphere::coefficient_bytes() const {
  size_t bytes = 0;
  for (auto& b : blocks_) {
    bytes += b.inverse_sound_square.nbytes();
    for (auto& d : b.axes)
      bytes += d->device_fan.defined() ? d->device_donors.nbytes() + d->device_fan.nbytes()
                                      : d->donors.capacity() * sizeof(Donors) + d->fan.bytes();
  }
  return bytes;
}

}  // namespace snap::lane_b
