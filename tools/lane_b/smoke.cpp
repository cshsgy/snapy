#include "sphere.hpp"

#include <sys/resource.h>
#include <iomanip>
#include <iostream>

#include <snap/coord/coord_rotation.hpp>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/layout/cubed_sphere_constants.h>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/meshblock.hpp>

namespace {
using namespace snap;
using namespace snap::lane_b;

torch::Tensor slab(torch::Tensor const& rows, const CoordinateImpl& c, int side) {
  int ng = c.options->nghost();
  int nx1 = c.iu() + 1 - c.il();
  if (side < 2)
    return rows.select(2, side == SIDE_L ? c.jl() : c.ju() + 1)
        .narrow(1, ng, c.ku() + 1 - c.kl()).narrow(2, c.il(), nx1);
  return rows.select(1, side == SIDE_B ? c.kl() : c.ku() + 1)
      .narrow(1, ng, c.ju() + 1 - c.jl()).narrow(2, c.il(), nx1);
}

std::vector<torch::Tensor> make_direction(const std::vector<torch::Tensor>& w,
                                           bool pressure) {
  std::vector<torch::Tensor> v;
  for (int b = 0; b < static_cast<int>(w.size()); ++b) {
    auto t = torch::zeros_like(w[b]);
    auto index = torch::arange(w[b][IPR].numel(), w[b].options()).view_as(w[b][IPR]);
    if (pressure) {
      t[IPR].copy_(10. * (0.003 * index + b).sin());
    } else {
      t[IVY].copy_(0.03 * (0.002 * index + b).cos());
      t[IVZ].copy_(0.04 * (0.004 * index - b).sin());
    }
    v.push_back(std::move(t));
  }
  return v;
}

void memory_output(size_t bytes, size_t blocks) {
  rusage usage{};
  TORCH_CHECK(getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
#ifdef __APPLE__
  const auto rss = static_cast<int64_t>(usage.ru_maxrss);
#else
  const auto rss = static_cast<int64_t>(usage.ru_maxrss) * 1024;
#endif
  std::cout << "blocks=" << blocks << " coefficient_peak_bytes=" << bytes
            << " coefficient_per_block_bytes=" << bytes / blocks
            << " process_peak_rss_bytes=" << rss << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  TORCH_CHECK(argc == 3, "usage: lane_b_sphere DECK {mesh|memory}");
  const std::string mode = argv[2];
  TORCH_CHECK(mode == "mesh" || mode == "memory", "unknown mode");
  at::set_num_threads(1);
  auto opts = MeshOptionsImpl::create();
  opts->block(MeshBlockOptionsImpl::from_yaml(argv[1]));
  opts->blocks_per_process(6);
  auto mesh = Mesh(opts);
  mesh->to(torch::kCPU, torch::kFloat64);
  std::vector<torch::Tensor> base;
  std::array<size_t, 6> panel_to_block{};
  for (size_t b = 0; b < mesh->blocks.size(); ++b) {
    auto block = mesh->blocks[b];
    auto lay = block->get_layout();
    int panel = std::get<2>(lay->loc_of(lay->options->rank()));
    panel_to_block[panel] = b;
    auto c = block->pcoord;
    auto w = block->phydro->named_buffers()["D"].clone().zero_();
    auto z = c->x1v.view({1, 1, -1}) - c->x1v[c->il()];
    auto p = 1.e5 * torch::exp(-z / 1.8e5);
    w[IPR].copy_(p);
    w[IDN].copy_(p / 8.1e5);
    w[IVY].fill_(12.);
    w[IVZ].fill_(-4.);
    w[ICY].fill_(0.002);
    w[ICY + 3].fill_(0.0002);
    base.push_back(w);
  }
  TORCH_CHECK(base.size() == 6, "expected all six panels in one process");
  FrozenSphere action(mesh, base);
  memory_output(action.coefficient_bytes(), base.size());
  if (mode == "memory") return 0;

  MeshVariables halo(base.size());
  for (int panel = 0; panel < 6; ++panel) {
    const auto b = panel_to_block[panel];
    auto c = mesh->blocks[b]->pcoord;
    auto w = torch::zeros_like(base[b]);
    w[IPR].slice(0, c->kl(), c->ku() + 1)
          .slice(1, c->jl(), c->ju() + 1).fill_(panel + 1.);
    halo[b]["hydro_w"] = w;
  }
  mesh->exchange_ghost_zones(halo, kPrimitive);
  double halo_error = 0.;
  for (int panel = 0; panel < 6; ++panel) {
    const auto b = panel_to_block[panel];
    auto c = mesh->blocks[b]->pcoord;
    auto p = halo[b].at("hydro_w")[IPR];
    for (int side = 0; side < 4; ++side) {
      auto edge = CS_FACE_EDGES[panel][side];
      auto row = side < 2 ?
          p.select(1, side == SIDE_L ? c->jl() - 1 : c->ju() + 1)
              .slice(0, c->kl() + 2, c->ku() - 1) :
          p.select(0, side == SIDE_B ? c->kl() - 1 : c->ku() + 1)
              .slice(0, c->jl() + 2, c->ju() - 1);
      const auto interior_x1 = row.slice(1, c->il(), c->iu() + 1);
      halo_error = std::max(halo_error,
                            (interior_x1 - (edge.nface + 1.)).abs().max().item<double>());
    }
  }
  std::vector<std::array<torch::Tensor, 2>> shared_flux;
  for (auto& block : mesh->blocks) {
    auto& reg = block->phydro->flux_register();
    shared_flux.push_back({reg.total(2).clone(), reg.total(3).clone()});
  }

  auto p = make_direction(base, true);
  auto u = make_direction(base, false);
  auto pa = action.apply(p);
  auto ua = action.apply(u);
  std::vector<torch::Tensor> both;
  for (size_t b = 0; b < p.size(); ++b) both.push_back(p[b] + u[b]);
  auto total = action.apply(both);
  double error = 0., scale = 0.;
  for (size_t b = 0; b < p.size(); ++b) {
    auto c = mesh->blocks[b]->pcoord;
    auto interior = [&](torch::Tensor t) {
      return t.slice(1, c->kl(), c->ku() + 1)
          .slice(2, c->jl(), c->ju() + 1).slice(3, c->il(), c->iu() + 1);
    };
    error = std::max(error, interior(total[b] - pa[b] - ua[b]).abs().max().item<double>());
    scale = std::max(scale, interior(total[b]).abs().max().item<double>());
  }
  const auto flux = action.face_flux(both);
  for (size_t b = 0; b < base.size(); ++b) {
    auto& reg = mesh->blocks[b]->phydro->flux_register();
    TORCH_CHECK(torch::equal(shared_flux[b][0], reg.total(2)) &&
                torch::equal(shared_flux[b][1], reg.total(3)), "physical register changed");
  }
  int64_t count = 0, mismatch = 0;
  double mom_error = 0., mom_scale = 0.;
  for (int panel = 0; panel < 6; ++panel)
    for (int side = 0; side < 4; ++side) {
      auto e = CS_FACE_EDGES[panel][side];
      const auto b = panel_to_block[panel], nb = panel_to_block[e.nface];
      auto a = slab(flux[b].rows[side / 2], *mesh->blocks[b]->pcoord, side);
      auto n = slab(flux[nb].rows[e.nside / 2], *mesh->blocks[nb]->pcoord, e.nside);
      const double sign = (side % 2) == (e.nside % 2) ? -1. : 1.;
      auto mapped = e.rev ? n.flip(1) : n;
      mapped = sign * mapped;
      for (int row = 0; row < a.size(0); ++row) {
        if (row >= IVX && row <= IVZ) continue;
        count += a[row].numel();
        mismatch += (a[row] != mapped[row]).sum().item<int64_t>();
      }
      auto cart = [&](const torch::Tensor& values, size_t k, int s, int face) {
        auto c = mesh->blocks[k]->pcoord;
        const auto along = [&](torch::Tensor x, int lo, int hi) {
          return x.slice(0, lo, hi + 1).view({-1, 1});
        };
        torch::Tensor alpha, beta, cosine;
        if (s < 2) {
          const int j = s == SIDE_L ? c->jl() : c->ju() + 1;
          alpha = c->x2f[j];
          beta = along(c->x3v, c->kl(), c->ku());
          cosine = along(c->cosine_face2_kj.select(1, j), c->kl(), c->ku());
        } else {
          const int q = s == SIDE_B ? c->kl() : c->ku() + 1;
          alpha = along(c->x2v, c->jl(), c->ju());
          beta = c->x3f[q];
          cosine = along(c->cosine_face3_kj.select(0, q), c->jl(), c->ju());
        }
        auto out = values.narrow(0, IVX, 3).clone();
        PanelRotation().face_rows_to_cart_(out, face, alpha, beta, cosine);
        return out;
      };
      auto av = cart(a, b, side, panel);
      auto nv = cart(n, nb, e.nside, e.nface);
      if (e.rev) nv = nv.flip(1);
      mom_error = std::max(mom_error, (av - sign * nv).abs().max().item<double>());
      mom_scale = std::max(mom_scale, av.abs().max().item<double>());
    }
  std::cout << std::setprecision(12) << "sphere: panels=6 signed_scalar_rows="
            << count << " mismatches=" << mismatch
            << " relative_rotated_momentum_mismatch=" << mom_error / mom_scale
            << " relative_linearity_error=" << error / scale
            << " scalar_halo_max_abs_error=" << halo_error
            << " physical_register_unchanged=true" << '\n';
  TORCH_CHECK(halo_error < 1e-13 && count > 0 && mismatch == 0 && mom_scale > 0. &&
                  mom_error / mom_scale < 1e-13 && scale > 0. && error / scale < 1e-13,
              "seam or frozen-linearity check failed");
}
