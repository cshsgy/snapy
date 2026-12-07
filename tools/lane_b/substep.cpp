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

// one ghost-included exchange of the conserved perturbation (rows IDN, IVY,
// IVZ, IPR used: drho, dm2, dm3, dE), the path the native stage uses for
// hydro_u (MeshBlockImpl::exchange_state: interpolating, kConserved, with the
// cell-centre momentum rotation at panel edges)
void exchange_perturbation(Mesh mesh, Tensors& d) {
  MeshVariables vars(d.size());
  for (size_t b = 0; b < d.size(); ++b) vars[b]["hydro_u"] = d[b];
  mesh->exchange(vars, SyncOptions().type(kConserved).interpolate(true).phyid(kSubstepHaloTag));
}

// face averages along dim of a cell field (full grid, ghosts included)
torch::Tensor faces(const torch::Tensor& x, int dim) {
  auto n = x.size(dim);
  return 0.5 * (x.narrow(dim, 0, n - 1) + x.narrow(dim, 1, n - 1));
}
torch::Tensor left(const torch::Tensor& x, int dim) { return x.narrow(dim, 0, x.size(dim) - 1); }
torch::Tensor right(const torch::Tensor& x, int dim) { return x.narrow(dim, 1, x.size(dim) - 1); }
// flux difference into the cells 1..cells-2 along dim, divided by the physical
// spacing of those cells (dx has the full cell count along dim)
torch::Tensor divergence(const torch::Tensor& f, int dim, const torch::Tensor& dx) {
  auto n = f.size(dim);  // faces = cells - 1
  return (f.narrow(dim, 1, n - 1) - f.narrow(dim, 0, n - 1)) / dx.narrow(dim, 1, n - 1);
}

struct Coefficients {  // frozen at the half step's state, per direction
  torch::Tensor rho_f, c_f, rhoc_f, h_f, inv_c_f;
};

struct BlockProbe {
  int dims[2] = {1, 0};  // on a 3D field [nx3, nx2, nx1]: x2 is dim 1, x3 is dim 0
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
  Tensors d(n), w(n);
  for (size_t b = 0; b < n; ++b) {
    w[b] = vars[b].at("hydro_w");
    d[b] = torch::zeros_like(vars[b].at("hydro_u"));
    // physical spacings on the gnomonic grid: radius times the angular
    // increment of the cell (metric factors left out; cost only)
    auto c = mesh->blocks[b]->pcoord;
    auto x1v = c->x1v.to(w[b].options());
    auto dx2 = (c->x2f.slice(0, 1) - c->x2f.slice(0, 0, c->x2f.numel() - 1)).to(w[b].options());
    auto dx3 = (c->x3f.slice(0, 1) - c->x3f.slice(0, 0, c->x3f.numel() - 1)).to(w[b].options());
    TORCH_CHECK(dx2.numel() == w[b].size(2) && dx3.numel() == w[b].size(1) && x1v.numel() == w[b].size(3),
                "probe spacing shapes do not match the block");
    probes[b].dx[0] = x1v.view({1, 1, -1}) * dx2.view({1, -1, 1});
    probes[b].dx[1] = x1v.view({1, 1, -1}) * dx3.view({-1, 1, 1});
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
      auto dp = w[b][IPR] * (x * .731).sin() * 1e-6;
      d[b][IDN].copy_(dp / probes[b].c2_cell);                 // drho (isentropic)
      d[b][IVY].copy_(probes[b].rho_cell * (x * .219).cos() * 1e-3);  // dm2
      d[b][IVZ].copy_(probes[b].rho_cell * (x * .331).cos() * 1e-3);  // dm3
      d[b][IPR].copy_(2.5 * dp);                               // dE proxy
    }
  };
  const double tau = dt / substeps;  // the substep (cost does not depend on it)
  auto forward_momentum = [&](size_t b, int a) {
    auto& pb = probes[b];
    int dim = pb.dims[a];
    auto dp = pb.c2_cell * d[b][IDN];              // dp = c^2 drho (frozen EOS)
    auto du = d[b][pb.vel_row[a]] / pb.rho_cell;  // du = dm / rho
    // F_m = (dp_L + dp_R)/2 + rho c (du_L - du_R)/2
    auto fm = faces(dp, dim) + 0.5 * pb.coef[a].rhoc_f * (left(du, dim) - right(du, dim));
    auto div = divergence(fm, dim, pb.dx[a]);
    d[b][pb.vel_row[a]].narrow(dim, 1, du.size(dim) - 2).sub_(tau * div);
  };
  auto backward_mass_energy = [&](size_t b, int a) {
    auto& pb = probes[b];
    int dim = pb.dims[a];
    auto drho = d[b][IDN];
    auto dp = pb.c2_cell * drho;
    auto du = d[b][pb.vel_row[a]] / pb.rho_cell;  // the updated momentum
    // F_rho = rho (du_L + du_R)/2 + (dp_L - dp_R)/(2c);  F_E = h F_rho
    auto frho = pb.coef[a].rho_f * faces(du, dim) + pb.coef[a].inv_c_f * (left(dp, dim) - right(dp, dim));
    auto fe = pb.coef[a].h_f * frho;
    auto m = drho.size(dim) - 2;
    drho.narrow(dim, 1, m).sub_(tau * divergence(frho, dim, pb.dx[a]));
    d[b][IPR].narrow(dim, 1, m).sub_(tau * divergence(fe, dim, pb.dx[a]));
  };
  // two exchanges per substep (round 2 review, Zoey): the backward update reads
  // the updated momentum of the neighbour, the next forward update reads the
  // updated pressure
  auto substep = [&] {
    for (size_t b = 0; b < n; ++b)
      for (int a = 0; a < 2; ++a) forward_momentum(b, a);
    exchange_perturbation(mesh, d);
    for (size_t b = 0; b < n; ++b)
      for (int a = 0; a < 2; ++a) backward_mass_energy(b, a);
    exchange_perturbation(mesh, d);
  };
  auto exchange_only = [&] { exchange_perturbation(mesh, d); };

  // growth report: max |d| over the interior of every block, per row, after each phase
  auto report = [&](const std::string& phase) {
    if (rank != 0) return;
    std::cout << "substep probe " << phase << " max|d| interior:";
    for (int row : {IDN, IVY, IVZ, IPR}) {
      double m = 0.;
      for (size_t b = 0; b < n; ++b) {
        auto c = mesh->blocks[b]->pcoord;
        auto cells = d[b][row].slice(-3, c->kl(), c->ku() + 1).slice(-2, c->jl(), c->ju() + 1)
                         .slice(-1, c->il(), c->iu() + 1);
        m = std::max(m, cells.abs().max().item<double>());
      }
      std::cout << ' ' << row << ':' << m;
    }
    std::cout << std::endl;
  };
  build();
  seed();
  report("seed");
  for (int i = 0; i < 3; ++i) substep();
  report("after 3 warm substeps");
  for (int i = 0; i < samples; ++i) timing.measure("substep_build", device, build);
  seed();
  for (int i = 0; i < samples; ++i) timing.measure("substep", device, substep);
  report("after timed substeps");
  for (int i = 0; i < samples; ++i) timing.measure("substep_exchange", device, exchange_only);
  // a half step as the design runs it: build + n substeps (one build per half step)
  seed();
  for (int i = 0; i < 3; ++i) {
    timing.measure("substep_halfstep", device, [&] {
      build();
      for (int k = 0; k < substeps; ++k) substep();
    });
    report("after half step " + std::to_string(i + 1));
  }
  for (const auto& t : d) {
    auto c = mesh->blocks[&t - &d[0]]->pcoord;
    auto cells = t.slice(-3, c->kl(), c->ku() + 1).slice(-2, c->jl(), c->ju() + 1).slice(-1, c->il(), c->iu() + 1);
    TORCH_CHECK(cells.isfinite().all().item<bool>(), "nonfinite substep probe (interior)");
  }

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
    << "\",\"exchanges_per_substep\":2,\"local_blocks\":" << n
    << ",\"substeps\":" << substeps << ",\"samples\":" << samples
    << ",\"control_stage_seconds\":" << stage << ",\"substep_seconds\":" << sub
    << ",\"substep_exchange_seconds\":" << ex << ",\"substep_build_seconds\":" << bld
    << ",\"halfstep_seconds\":" << half
    << ",\"s_substep_over_stage\":" << sub / stage
    << ",\"s_kernels_only\":" << (sub - ex) / stage
    << ",\"s_build_over_stage\":" << bld / stage
    << ",\"halfstep_over_stage\":" << half / stage << "}\n";
  f.close();
  std::cout << std::setprecision(6) << "substep probe rank=" << rank << " blocks=" << n
            << " exchanges/substep=2 n=" << substeps << " control_stage=" << stage << " s substep=" << sub << " s (exchange " << ex
            << " s) build=" << bld << " s halfstep(build+" << substeps << " substeps)=" << half
            << " s | s=" << sub / stage << " s_kernels=" << (sub - ex) / stage
            << " build/stage=" << bld / stage << " halfstep/stage=" << half / stage << std::endl;
}

}  // namespace snap::lane_b
