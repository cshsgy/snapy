#include "substep.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>

#include <snap/snap.h>
#include <snap/layout/layout.hpp>

namespace snap::lane_b {
namespace {
constexpr int kSubstepHaloTag = 27;
using Tensors = std::vector<torch::Tensor>;

// one ghost-included exchange of a hydro_w-shaped perturbation (rows IDN,
// IVY, IVZ, IPR used), the interpolating cross-panel primitive path with the
// panel rotation of the velocity rows, as FrozenSphere's halo does
void exchange_perturbation(Mesh mesh, Tensors& d) {
  MeshVariables vars(d.size());
  for (size_t b = 0; b < d.size(); ++b) vars[b]["hydro_w"] = d[b];
  mesh->exchange(vars, SyncOptions().type(kPrimitive).interpolate(true).phyid(kSubstepHaloTag));
}

// face averages along dim of a cell field (full grid, ghosts included)
torch::Tensor faces(const torch::Tensor& x, int dim) {
  auto n = x.size(dim);
  return 0.5 * (x.narrow(dim, 0, n - 1) + x.narrow(dim, 1, n - 1));
}
torch::Tensor left(const torch::Tensor& x, int dim) { return x.narrow(dim, 0, x.size(dim) - 1); }
torch::Tensor right(const torch::Tensor& x, int dim) { return x.narrow(dim, 1, x.size(dim) - 1); }
// flux difference into the cells 1..n-2 along dim, divided by the spacing
torch::Tensor divergence(const torch::Tensor& f, int dim, const torch::Tensor& dx) {
  auto n = f.size(dim);
  return (f.narrow(dim, 1, n - 1) - f.narrow(dim, 0, n - 1)) / dx;
}

struct Coefficients {  // frozen at the half step's state, per direction
  torch::Tensor rho_f, c_f, rhoc_f, h_f, inv_c_f;
};

struct BlockProbe {
  int dims[2] = {2, 1};  // x2 is tensor dim 2, x3 is tensor dim 1
  torch::Tensor rho_cell, c2_cell, dx[2];
  Coefficients coef[2];
  int vel_row[2] = {IVY, IVZ};
};
}  // namespace

void substep_probe(Mesh mesh, MeshVariables& vars, int substeps, int samples,
                   double dt, const torch::Device& device,
                   const std::filesystem::path& output, int rank, Timing& timing) {
  const size_t n = vars.size();
  timing.active = true;
  // one control stage on the live state, timed as jupiter.cpp times it
  for (int i = 0; i < 3; ++i) mesh->forward(vars, dt, 0);
  for (int i = 0; i < samples; ++i)
    timing.measure("control_native_stage", device, [&] { mesh->forward(vars, dt, i % 4); });

  std::vector<BlockProbe> probes(n);
  Tensors d(n), dE(n), w(n);
  for (size_t b = 0; b < n; ++b) {
    w[b] = vars[b].at("hydro_w");
    d[b] = torch::zeros_like(w[b]);
    dE[b] = torch::zeros_like(w[b][IDN]);
    auto c = mesh->blocks[b]->pcoord;
    probes[b].dx[0] = c->dx2f.view({1, -1, 1});
    probes[b].dx[1] = c->dx3f.view({-1, 1, 1});
  }
  auto build = [&] {
    for (size_t b = 0; b < n; ++b) {
      auto& pb = probes[b];
      auto c = mesh->blocks[b]->phydro->peos->sound_speed(w[b]);
      pb.rho_cell = w[b][IDN];
      pb.c2_cell = c * c;
      auto h = 3.5 * pb.c2_cell;  // enthalpy proxy c^2 gamma/(gamma-1); cost only
      for (int a = 0; a < 2; ++a) {
        int dim = pb.dims[a];
        pb.coef[a].rho_f = faces(pb.rho_cell, dim);
        pb.coef[a].c_f = faces(c, dim);
        pb.coef[a].rhoc_f = pb.coef[a].rho_f * pb.coef[a].c_f;
        pb.coef[a].h_f = faces(h, dim);
        pb.coef[a].inv_c_f = 0.5 / pb.coef[a].c_f;
      }
    }
  };
  // a small perturbation to work on (cost only; keeps the arithmetic non-trivial)
  auto seed = [&] {
    for (size_t b = 0; b < n; ++b) {
      auto x = torch::arange(w[b][IPR].numel(), w[b].options()).view_as(w[b][IPR]);
      d[b][IPR].copy_(w[b][IPR] * (x * .731).sin() * 1e-6);
      d[b][IDN].copy_(d[b][IPR] / probes[b].c2_cell);
      d[b][IVY].copy_((x * .219).cos() * 1e-3);
      d[b][IVZ].copy_((x * .331).cos() * 1e-3);
      dE[b].zero_();
    }
  };
  const double tau = dt / substeps;  // the substep (cost does not depend on it)
  auto forward_momentum = [&](size_t b, int a) {
    auto& pb = probes[b];
    int dim = pb.dims[a];
    auto dp = d[b][IPR], du = d[b][pb.vel_row[a]];
    // F_m = (dp_L + dp_R)/2 + rho c (du_L - du_R)/2
    auto fm = faces(dp, dim) + 0.5 * pb.coef[a].rhoc_f * (left(du, dim) - right(du, dim));
    auto div = divergence(fm, dim, pb.dx[a]);
    auto cells = du.narrow(dim, 1, du.size(dim) - 2);
    cells.sub_(tau * div / pb.rho_cell.narrow(dim, 1, du.size(dim) - 2));
  };
  auto backward_mass_energy = [&](size_t b, int a) {
    auto& pb = probes[b];
    int dim = pb.dims[a];
    auto dp = d[b][IPR], du = d[b][pb.vel_row[a]], drho = d[b][IDN];
    // F_rho = rho (du_L + du_R)/2 + (dp_L - dp_R)/(2c);  F_E = h F_rho
    auto frho = pb.coef[a].rho_f * faces(du, dim) + pb.coef[a].inv_c_f * (left(dp, dim) - right(dp, dim));
    auto fe = pb.coef[a].h_f * frho;
    auto m = drho.size(dim) - 2;
    drho.narrow(dim, 1, m).sub_(tau * divergence(frho, dim, pb.dx[a]));
    dE[b].narrow(dim, 1, m).sub_(tau * divergence(fe, dim, pb.dx[a]));
  };
  auto substep = [&] {
    for (size_t b = 0; b < n; ++b)
      for (int a = 0; a < 2; ++a) forward_momentum(b, a);
    for (size_t b = 0; b < n; ++b)
      for (int a = 0; a < 2; ++a) backward_mass_energy(b, a);
    for (size_t b = 0; b < n; ++b) d[b][IPR].copy_(d[b][IDN] * probes[b].c2_cell);  // dp = c^2 drho
    exchange_perturbation(mesh, d);
  };
  auto exchange_only = [&] { exchange_perturbation(mesh, d); };

  build();
  seed();
  for (int i = 0; i < 3; ++i) substep();
  for (int i = 0; i < samples; ++i) timing.measure("substep_build", device, build);
  seed();
  for (int i = 0; i < samples; ++i) timing.measure("substep", device, substep);
  for (int i = 0; i < samples; ++i) timing.measure("substep_exchange", device, exchange_only);
  // a half step as the design runs it: build + n substeps (one build per half step)
  seed();
  for (int i = 0; i < 3; ++i) {
    timing.measure("substep_halfstep", device, [&] {
      build();
      for (int k = 0; k < substeps; ++k) substep();
    });
  }
  for (const auto& t : d) TORCH_CHECK(t.isfinite().all().item<bool>(), "nonfinite substep probe");

  auto mean = [&](const std::string& k) {
    const auto& s = timing.samples.at(k);
    return s.seconds / s.count;
  };
  const double stage = mean("control_native_stage"), sub = mean("substep"),
               ex = mean("substep_exchange"), bld = mean("substep_build"),
               half = mean("substep_halfstep");
  std::filesystem::create_directories(output);
  std::ofstream f(output / ("rank-" + std::to_string(rank) + ".json"));
  f << std::setprecision(17) << "{\"rank\":" << rank << ",\"device\":\"" << device.str()
    << "\",\"substeps\":" << substeps << ",\"samples\":" << samples
    << ",\"control_stage_seconds\":" << stage << ",\"substep_seconds\":" << sub
    << ",\"substep_exchange_seconds\":" << ex << ",\"substep_build_seconds\":" << bld
    << ",\"halfstep_seconds\":" << half
    << ",\"s_substep_over_stage\":" << sub / stage
    << ",\"s_kernels_only\":" << (sub - ex) / stage
    << ",\"s_build_over_stage\":" << bld / stage
    << ",\"halfstep_over_stage\":" << half / stage << "}\n";
  f.close();
  std::cout << std::setprecision(6) << "substep probe rank=" << rank << " n=" << substeps
            << " control_stage=" << stage << " s substep=" << sub << " s (exchange " << ex
            << " s) build=" << bld << " s halfstep(build+" << substeps << " substeps)=" << half
            << " s | s=" << sub / stage << " s_kernels=" << (sub - ex) / stage
            << " build/stage=" << bld / stage << " halfstep/stage=" << half / stage << std::endl;
}

}  // namespace snap::lane_b
