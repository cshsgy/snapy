#include "substep.hpp"

#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>

#include <configure.h>
#ifdef USE_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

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


void bare_exchange_probe(Mesh mesh, MeshVariables& vars, int samples, bool capture, bool split,
                         const torch::Device& device, const std::filesystem::path& output,
                         int rank, Timing& timing) {
  const size_t n = vars.size();
  timing.active = true;
  Tensors d(n);
  const int nghost = mesh->blocks[0]->pcoord->options->nghost();
  // a perturbation in the exchanged rows (drho, dm2, dm3, dE), interior and ghosts
  auto seed = [&] {
    for (size_t b = 0; b < n; ++b) {
      auto w = vars[b].at("hydro_w");
      if (!d[b].defined()) d[b] = torch::zeros_like(vars[b].at("hydro_u"));
      d[b].zero_();
      auto x = torch::arange(w[IPR].numel(), w.options()).view_as(w[IPR]);
      d[b][IDN].copy_(w[IDN] * (x * .731).sin() * 1e-6);
      d[b][IVY].copy_(w[IDN] * (x * .219).cos() * 1e-3);
      d[b][IVZ].copy_(w[IDN] * (x * .331).cos() * 1e-3);
      d[b][IPR].copy_(w[IPR] * (x * .731).sin() * 2.5e-6);
    }
  };
  auto interior = [&](size_t b, int row) {
    auto c = mesh->blocks[b]->pcoord;
    return d[b][row].slice(-3, c->kl(), c->ku() + 1).slice(-2, c->jl(), c->ju() + 1)
        .slice(-1, c->il(), c->iu() + 1);
  };
  auto report = [&](const std::string& phase) {  // every rank: the run is per rank
    std::cout << "bare exchange rank=" << rank << ' ' << phase << " max|d| interior:";
    for (int row : {IDN, IVY, IVZ, IPR}) {
      double m = 0.;
      for (size_t b = 0; b < n; ++b) m = std::max(m, interior(b, row).abs().max().item<double>());
      std::cout << ' ' << row << ':' << m;
    }
    std::cout << std::endl;
  };
  auto exchange = [&] { exchange_perturbation(mesh, d); };

  seed();
  report("seed");
  for (int i = 0; i < 3; ++i) exchange();
  report("after 3 warm exchanges");
  for (int i = 0; i < samples; ++i) timing.measure("bare_exchange_eager", device, exchange);
  report("after timed eager exchanges");
  for (size_t b = 0; b < n; ++b)
    TORCH_CHECK(d[b].isfinite().all().item<bool>(), "nonfinite bare exchange result");
  // the eager result of one exchange from the seed, the reference for a replay
  seed();
  exchange();
  Tensors reference(n);
  for (size_t b = 0; b < n; ++b) reference[b] = d[b].clone();
  // how much one exchange changes the seeded field (ghosts): the replay check
  // below is only meaningful when this is not zero
  double exchange_effect = 0.;
  seed();
  for (size_t b = 0; b < n; ++b)
    exchange_effect = std::max(exchange_effect, (reference[b] - d[b]).abs().max().item<double>());
  TORCH_CHECK(exchange_effect > 0., "the exchange left the seeded field unchanged");

  std::string capture_status = capture ? "not attempted" : "off";
  double captured = -1., replay_max_diff = -1.;
  if (capture) {
#ifdef USE_CUDA
    if (!device.is_cuda()) {
      capture_status = "failed: device is not cuda";
    } else {
      try {
        seed();
        device_wait(device);
        c10::cuda::CUDAGuard device_guard(device);
        auto side = c10::cuda::getStreamFromPool(false, device.index());
        at::cuda::CUDAEvent ready;
        ready.record(c10::cuda::getCurrentCUDAStream(device.index()));
        ready.block(side);
        auto graph = std::make_unique<at::cuda::CUDAGraph>();
        {
          c10::cuda::CUDAStreamGuard stream_guard(side);
          graph->capture_begin();
          try {
            exchange();
          } catch (...) {
            try { graph->capture_end(); } catch (...) {}
            throw;
          }
          graph->capture_end();
        }
        device_wait(device);
        // replay from the seed and compare with the eager exchange from the
        // same seed: a capture that missed work (another thread or stream)
        // does not reproduce it and is reported as failed
        seed();
        device_wait(device);
        graph->replay();
        device_wait(device);
        double diff = 0., scale = 0.;
        for (size_t b = 0; b < n; ++b) {
          diff = std::max(diff, (d[b] - reference[b]).abs().max().item<double>());
          scale = std::max(scale, reference[b].abs().max().item<double>());
        }
        replay_max_diff = diff;
        if (!(diff <= 1e-12 * scale)) {
          capture_status = "failed: replay differs from the eager exchange (max|diff| " +
                           std::to_string(diff) + ", max|eager| " + std::to_string(scale) +
                           "); the capture did not cover the exchange";
        } else {
          for (int i = 0; i < 3; ++i) graph->replay();
          device_wait(device);
          for (int i = 0; i < samples; ++i)
            timing.measure("bare_exchange_captured", device, [&] { graph->replay(); });
          const auto& s = timing.samples.at("bare_exchange_captured");
          captured = s.seconds / s.count;
          capture_status = "ok";
        }
      } catch (const c10::Error& e) {
        capture_status = std::string("failed: ") + e.what_without_backtrace();
      } catch (const std::exception& e) {
        capture_status = std::string("failed: ") + e.what();
      }
    }
#else
    capture_status = "failed: built without CUDA";
#endif
  }
  // the split (Xi, 1796681861): pack (begin_exchange), transfer
  // (launch_exchange and the host wait on its work handles) and unpack
  // (finalize_exchange) timed one after another, each bracketed by a device
  // sync so the pack has finished before the transfer stopwatch starts and
  // the unpack timer starts after the host wait has returned; then the same
  // with pack and unpack replayed from CUDA graphs and the transfer on the
  // host. One exchange per sample. Results are checked against the eager
  // exchange from the same seed.
  std::string split_status = split ? "not attempted" : "off";
  std::string split_capture_status = split ? "not attempted" : "off";
  double split_pack = -1., split_transfer = -1., split_unpack = -1., split_max_diff = -1.;
  double cap_pack = -1., cap_transfer = -1., cap_unpack = -1., cap_max_diff = -1.;
  if (split) {
    const auto opts = SyncOptions().type(kConserved).interpolate(true).phyid(kSubstepHaloTag);
    std::vector<Variables> bvars(n);
    for (size_t b = 0; b < n; ++b) bvars[b]["hydro_u"] = d[b];
    std::vector<std::vector<CommWorkPtr>> works(n);
    for (size_t b = 0; b < n; ++b) {
      auto lo = mesh->blocks[b]->get_layout();
      // one block per panel: MeshBlockImpl::exchange is then one
      // begin/launch/finalize round (no intra/cross-panel split, no corner pass)
      TORCH_CHECK(!(lo->options->is_cubed_sphere() && (lo->options->px() > 1 || lo->options->py() > 1)),
                  "the split probe needs one block per panel (the two-round exchange is not split)");
    }
    // one block per process (the six-GPU layout): the phases run on the calling
    // thread, so pack and unpack can be captured there. Several blocks per
    // process meet in a same-process rendezvous inside launch_exchange, so
    // they must run concurrently, on the mesh's worker pool; that path times
    // the eager split only
    auto for_blocks = [&](std::function<void(size_t)> f) {
      if (n == 1) f(0);
      else mesh->run_block_jobs(std::move(f));
    };
    auto pack = [&] { for_blocks([&](size_t b) { mesh->blocks[b]->begin_exchange(bvars[b], opts); }); };
    auto transfer = [&] {  // posts (and, for same-process peers, device copies), then the host wait
      for_blocks([&](size_t b) {
        mesh->blocks[b]->launch_exchange(opts, works[b]);
        for (auto& w : works[b])
          if (w) w->wait();
      });
    };
    auto unpack = [&] {
      for_blocks([&](size_t b) { mesh->blocks[b]->finalize_exchange(bvars[b], opts, works[b]); });
    };
    auto max_diff = [&] {
      double diff = 0.;
      for (size_t b = 0; b < n; ++b) diff = std::max(diff, (d[b] - reference[b]).abs().max().item<double>());
      return diff;
    };
    try {
      seed();
      for (int i = 0; i < 3; ++i) { pack(); transfer(); unpack(); }
      device_wait(device);
      split_max_diff = max_diff();
      TORCH_CHECK(split_max_diff == 0., "the split exchange differs from the eager exchange by ", split_max_diff);
      for (int i = 0; i < samples; ++i) {
        timing.measure("split_pack", device, pack);
        timing.measure("split_transfer", device, transfer);
        timing.measure("split_unpack", device, unpack);
      }
      auto mean = [&](const char* k) { const auto& s = timing.samples.at(k); return s.seconds / s.count; };
      split_pack = mean("split_pack"); split_transfer = mean("split_transfer"); split_unpack = mean("split_unpack");
      split_status = "ok";
    } catch (const std::exception& e) {
      split_status = std::string("failed: ") + e.what();
    }
#ifdef USE_CUDA
    if (split_status == "ok" && n != 1) {
      split_capture_status = "failed: the captured split needs one block per process";
    } else if (split_status == "ok" && device.is_cuda()) {
      try {
        seed();
        device_wait(device);
        c10::cuda::CUDAGuard device_guard(device);
        auto side = c10::cuda::getStreamFromPool(false, device.index());
        at::cuda::CUDAEvent ready;
        ready.record(c10::cuda::getCurrentCUDAStream(device.index()));
        ready.block(side);
        auto capture_one = [&](auto body) {
          auto graph = std::make_unique<at::cuda::CUDAGraph>();
          c10::cuda::CUDAStreamGuard stream_guard(side);
          graph->capture_begin();
          try {
            body();
          } catch (...) {
            try { graph->capture_end(); } catch (...) {}
            throw;
          }
          graph->capture_end();
          return graph;
        };
        // the pack graph: capture after a warm pack on the side stream (the
        // buffers it chose are restored before every host transfer, as the
        // native segment capture does)
        {
          c10::cuda::CUDAStreamGuard stream_guard(side);
          pack();
        }
        device_wait(device);
        auto pack_graph = capture_one(pack);
        std::vector<std::vector<std::vector<torch::Tensor>>> sends(n), recvs(n);
        for (size_t b = 0; b < n; ++b) {
          sends[b] = mesh->blocks[b]->send_bufs;
          recvs[b] = mesh->blocks[b]->recv_bufs;
        }
        auto restore = [&] {
          for (size_t b = 0; b < n; ++b) {
            mesh->blocks[b]->send_bufs = sends[b];
            mesh->blocks[b]->recv_bufs = recvs[b];
          }
        };
        device_wait(device);
        restore();
        transfer();
        device_wait(device);
        // the unpack graph: the work handles have been waited, so
        // finalize_exchange is device work only
        auto unpack_graph = capture_one(unpack);
        device_wait(device);
        auto captured_round = [&] {
          pack_graph->replay();
          device_wait(device);
          restore();
          transfer();
          device_wait(device);
          unpack_graph->replay();
          device_wait(device);
        };
        seed();
        device_wait(device);
        captured_round();
        cap_max_diff = max_diff();
        TORCH_CHECK(cap_max_diff == 0., "the captured split exchange differs from the eager exchange by ", cap_max_diff);
        for (int i = 0; i < 3; ++i) captured_round();
        for (int i = 0; i < samples; ++i) {
          timing.measure("captured_pack", device, [&] { pack_graph->replay(); });
          restore();
          timing.measure("host_transfer", device, transfer);
          timing.measure("captured_unpack", device, [&] { unpack_graph->replay(); });
        }
        auto mean = [&](const char* k) { const auto& s = timing.samples.at(k); return s.seconds / s.count; };
        cap_pack = mean("captured_pack"); cap_transfer = mean("host_transfer"); cap_unpack = mean("captured_unpack");
        split_capture_status = "ok";
      } catch (const c10::Error& e) {
        split_capture_status = std::string("failed: ") + e.what_without_backtrace();
      } catch (const std::exception& e) {
        split_capture_status = std::string("failed: ") + e.what();
      }
    } else if (split_status == "ok") {
      split_capture_status = "failed: device is not cuda";
    }
#else
    if (split_status == "ok") split_capture_status = "failed: built without CUDA";
#endif
  }
  const auto& e = timing.samples.at("bare_exchange_eager");
  const double eager = e.seconds / e.count;
  auto quote = [](std::string s) {
    std::string o;
    for (char ch : s) {
      if (ch == '"' || ch == '\\') o += '\\';
      if (ch == '\n') { o += ' '; continue; }
      o += ch;
    }
    return o;
  };
  std::filesystem::create_directories(output);
  std::ofstream f(output / ("rank-" + std::to_string(rank) + ".json"));
  f << std::setprecision(17) << "{\"rank\":" << rank << ",\"device\":\"" << device.str()
    << "\",\"probe\":\"bare_exchange\",\"local_blocks\":" << n << ",\"nghost\":" << nghost
    << ",\"samples\":" << samples << ",\"exchanges_per_substep\":1"
    << ",\"bare_exchange_eager_seconds\":" << eager
    << ",\"bare_exchange_captured_seconds\":" << captured
    << ",\"capture_status\":\"" << quote(capture_status) << "\""
    << ",\"replay_max_diff\":" << replay_max_diff
    << ",\"exchange_effect_max\":" << exchange_effect
    << ",\"split_status\":\"" << quote(split_status) << "\""
    << ",\"split_pack_seconds\":" << split_pack << ",\"split_transfer_seconds\":" << split_transfer
    << ",\"split_unpack_seconds\":" << split_unpack << ",\"split_max_diff\":" << split_max_diff
    << ",\"split_capture_status\":\"" << quote(split_capture_status) << "\""
    << ",\"captured_pack_seconds\":" << cap_pack << ",\"host_transfer_seconds\":" << cap_transfer
    << ",\"captured_unpack_seconds\":" << cap_unpack << ",\"captured_split_max_diff\":" << cap_max_diff
    << "}\n";
  f.close();
  std::cout << std::setprecision(6) << "bare exchange rank=" << rank << " blocks=" << n
            << " nghost=" << nghost << " samples=" << samples << " eager=" << eager
            << " s captured=" << (captured < 0 ? std::string("n/a") : std::to_string(captured) + " s")
            << " capture: " << capture_status << " (replay max|diff| " << replay_max_diff
            << ", exchange changes the seed by max " << exchange_effect << ")" << std::endl;
  if (split)
    std::cout << "bare exchange rank=" << rank << " split: " << split_status << " pack=" << split_pack
              << " transfer=" << split_transfer << " unpack=" << split_unpack << " s (sum "
              << split_pack + split_transfer + split_unpack << " s, eager total " << eager
              << " s, max|diff| vs eager " << split_max_diff << ") | captured: " << split_capture_status
              << " pack=" << cap_pack << " host transfer=" << cap_transfer << " unpack=" << cap_unpack
              << " s (sum " << cap_pack + cap_transfer + cap_unpack << " s, max|diff| vs eager "
              << cap_max_diff << ")" << std::endl;
}


// ---------------------------------------------------------------------------
// Round 3 step 0 (b): variant B's fast operator in the substep. The fast
// operator is the full upwind5/Godunov acoustic operator at rest, frozen at
// the stage state: per horizontal direction the characteristics
// w+- = dp +- rho c du_n are reconstructed at the faces with the five-point
// upwind stencil biased by their own direction, the Godunov flux is
// dp* = (w+_L + w-_R)/2, du* = (w+_L - w-_R)/(2 rho c), and F_m = dp*,
// F_rho = rho du*, F_E = h F_rho. Forward momentum, then backward mass and
// energy with the updated momentum (round 2's substep structure). Exchanges
// go through the captured pack, the host transfer and the captured unpack
// (one block per process); two per substep is the gating count, one per
// substep is timed as a non-gating variant. Cost only, as in round 2.
namespace {
struct ExchangeRounds {
  // the split exchange of bare_exchange_probe, held for repeated use
  Mesh mesh;
  std::vector<Variables> bvars;
  std::vector<std::vector<CommWorkPtr>> works;
  SyncOptions opts;
  size_t n;
  std::string capture_status = "not attempted";
#ifdef USE_CUDA
  std::unique_ptr<at::cuda::CUDAGraph> pack_graph, unpack_graph;
  std::vector<std::vector<std::vector<torch::Tensor>>> sends, recvs;
#endif
  ExchangeRounds(Mesh m, Tensors& d)
      : mesh(m), bvars(d.size()), works(d.size()),
        opts(SyncOptions().type(kConserved).interpolate(true).phyid(kSubstepHaloTag)), n(d.size()) {
    for (size_t b = 0; b < n; ++b) bvars[b]["hydro_u"] = d[b];
  }
  void for_blocks(std::function<void(size_t)> f) {
    if (n == 1) f(0);
    else mesh->run_block_jobs(std::move(f));
  }
  void pack() { for_blocks([&](size_t b) { mesh->blocks[b]->begin_exchange(bvars[b], opts); }); }
  void transfer() {
    for_blocks([&](size_t b) {
      mesh->blocks[b]->launch_exchange(opts, works[b]);
      for (auto& w : works[b])
        if (w) w->wait();
    });
  }
  void unpack() { for_blocks([&](size_t b) { mesh->blocks[b]->finalize_exchange(bvars[b], opts, works[b]); }); }
  void eager() { pack(); transfer(); unpack(); }
  bool captured_ok() const { return capture_status == "ok"; }
  // the captured round: pack replay, buffers restored, host transfer, unpack replay
  void captured() {
#ifdef USE_CUDA
    pack_graph->replay();
    for (size_t b = 0; b < n; ++b) {
      mesh->blocks[b]->send_bufs = sends[b];
      mesh->blocks[b]->recv_bufs = recvs[b];
    }
    transfer();
    unpack_graph->replay();
#endif
  }
  // the exchange the substep uses: captured when valid, else eager
  void round() { if (captured_ok()) captured(); else eager(); }
  void capture(const torch::Device& device) {
#ifdef USE_CUDA
    if (n != 1) { capture_status = "unavailable: the captured split needs one block per process"; return; }
    if (!device.is_cuda()) { capture_status = "unavailable: device is not cuda"; return; }
    try {
      device_wait(device);
      c10::cuda::CUDAGuard device_guard(device);
      auto side = c10::cuda::getStreamFromPool(false, device.index());
      at::cuda::CUDAEvent ready;
      ready.record(c10::cuda::getCurrentCUDAStream(device.index()));
      ready.block(side);
      auto capture_one = [&](auto body) {
        auto graph = std::make_unique<at::cuda::CUDAGraph>();
        c10::cuda::CUDAStreamGuard stream_guard(side);
        graph->capture_begin();
        try { body(); } catch (...) { try { graph->capture_end(); } catch (...) {} throw; }
        graph->capture_end();
        return graph;
      };
      { c10::cuda::CUDAStreamGuard stream_guard(side); pack(); }
      device_wait(device);
      pack_graph = capture_one([&] { pack(); });
      sends.resize(n); recvs.resize(n);
      for (size_t b = 0; b < n; ++b) { sends[b] = mesh->blocks[b]->send_bufs; recvs[b] = mesh->blocks[b]->recv_bufs; }
      device_wait(device);
      for (size_t b = 0; b < n; ++b) { mesh->blocks[b]->send_bufs = sends[b]; mesh->blocks[b]->recv_bufs = recvs[b]; }
      transfer();
      device_wait(device);
      unpack_graph = capture_one([&] { unpack(); });
      device_wait(device);
      capture_status = "ok";
    } catch (const c10::Error& e) {
      capture_status = std::string("failed: ") + e.what_without_backtrace();
    } catch (const std::exception& e) {
      capture_status = std::string("failed: ") + e.what();
    }
#else
    capture_status = "unavailable: built without CUDA";
#endif
  }
};
}  // namespace

void variant_b_probe(Mesh mesh, MeshVariables& vars, int samples, double dt,
                     const torch::Device& device, const std::filesystem::path& output,
                     int rank, Timing& timing, bool fb) {
  // fb: the centred forward-backward substep on (p', u_h, v_h) of the split-explicit
  // design (ADI thread 1797009349) in place of variant B's upwind5 characteristics:
  // pressure (mass + energy rows) first from the centred divergence of the momentum,
  // then the momentum from the centred gradient of the updated pressure. The
  // forward update covers cells 1..N-2 and the backward one cells 2..N-3, so one
  // exchange round per substep leaves the interior (3..N-4) exact: the 1x mode is
  // the gating one for FB (two substeps per round would need a 4-row halo).
  const char* tag = fb ? "FB probe" : "B probe";
  const size_t n = vars.size();
  timing.active = true;
  const int nghost = mesh->blocks[0]->pcoord->options->nghost();
  TORCH_CHECK(nghost >= 3, "variant B's upwind5 stencil needs three ghost cells, the deck has ", nghost);
  for (int i = 0; i < 3; ++i) mesh->forward(vars, dt, 0);
  for (int i = 0; i < samples; ++i)
    timing.measure("control_native_stage", device, [&] { mesh->forward(vars, dt, i % 4); });

  struct Coef { torch::Tensor rho_f, rhoc_f, inv_rhoc_f, h_f; };
  struct Block {
    int dims[2] = {1, 0};
    int vel_row[2] = {IVY, IVZ};
    torch::Tensor rho_cell, c2_cell, rhoc_cell, dx[2];
    Coef coef[2];
  };
  std::vector<Block> blocks(n);
  Tensors d(n), w(n);
  for (size_t b = 0; b < n; ++b) {
    w[b] = vars[b].at("hydro_w");
    d[b] = torch::zeros_like(vars[b].at("hydro_u"));
    auto c = mesh->blocks[b]->pcoord;
    auto x1v = c->x1v.to(w[b].options());
    auto dx2 = (c->x2f.slice(0, 1) - c->x2f.slice(0, 0, c->x2f.numel() - 1)).to(w[b].options());
    auto dx3 = (c->x3f.slice(0, 1) - c->x3f.slice(0, 0, c->x3f.numel() - 1)).to(w[b].options());
    TORCH_CHECK(dx2.numel() == w[b].size(2) && dx3.numel() == w[b].size(1) && x1v.numel() == w[b].size(3),
                "probe spacing shapes do not match the block");
    blocks[b].dx[0] = x1v.view({1, 1, -1}) * dx2.view({1, -1, 1});
    blocks[b].dx[1] = x1v.view({1, 1, -1}) * dx3.view({-1, 1, 1});
    TORCH_CHECK(w[b].size(1) >= 7 && w[b].size(2) >= 7, "block too small for the upwind5 stencil");
  }
  // faces f = 2 .. N-4 of a cell field with N cells along dim (the faces whose
  // upwind5 stencils lie inside the three ghost layers); face f sits between
  // cells f and f+1
  auto at = [](const torch::Tensor& x, int dim, int off) {
    auto N = x.size(dim);
    return x.narrow(dim, 2 + off, N - 5);
  };
  auto face_mean = [&](const torch::Tensor& x, int dim) { return 0.5 * (at(x, dim, 0) + at(x, dim, 1)); };
  auto upwind5_plus = [&](const torch::Tensor& x, int dim) {  // biased to the left (wave moving +)
    return (2. * at(x, dim, -2) - 13. * at(x, dim, -1) + 47. * at(x, dim, 0) + 27. * at(x, dim, 1) - 3. * at(x, dim, 2)) / 60.;
  };
  auto upwind5_minus = [&](const torch::Tensor& x, int dim) {  // biased to the right (wave moving -)
    return (-3. * at(x, dim, -1) + 27. * at(x, dim, 0) + 47. * at(x, dim, 1) - 13. * at(x, dim, 2) + 2. * at(x, dim, 3)) / 60.;
  };
  // flux difference into cells 3 .. N-4 (the interior at nghost 3), over the spacing
  auto div_interior = [&](const torch::Tensor& f, int dim, const torch::Tensor& dx) {
    auto m = f.size(dim) - 1;  // N-6 cells
    return (f.narrow(dim, 1, m) - f.narrow(dim, 0, m)) / dx.narrow(dim, 3, m);
  };
  auto build = [&] {  // once per half step: frozen coefficients
    for (size_t b = 0; b < n; ++b) {
      auto& pb = blocks[b];
      auto c = mesh->blocks[b]->phydro->peos->sound_speed(w[b]);
      pb.rho_cell = w[b][IDN];
      pb.c2_cell = c * c;
      pb.rhoc_cell = pb.rho_cell * c;
      auto h = 3.5 * pb.c2_cell;
      for (int a = 0; a < 2; ++a) {
        int dim = pb.dims[a];
        pb.coef[a].rho_f = face_mean(pb.rho_cell, dim);
        pb.coef[a].rhoc_f = face_mean(pb.rhoc_cell, dim);
        pb.coef[a].inv_rhoc_f = 0.5 / pb.coef[a].rhoc_f;
        pb.coef[a].h_f = face_mean(h, dim);
      }
    }
  };
  auto seed = [&] {
    for (size_t b = 0; b < n; ++b) {
      auto x = torch::arange(w[b][IPR].numel(), w[b].options()).view_as(w[b][IPR]);
      auto dp = w[b][IPR] * (x * .731).sin() * 1e-6;
      d[b].zero_();
      d[b][IDN].copy_(dp / blocks[b].c2_cell);
      d[b][IVY].copy_(blocks[b].rho_cell * (x * .219).cos() * 1e-3);
      d[b][IVZ].copy_(blocks[b].rho_cell * (x * .331).cos() * 1e-3);
      d[b][IPR].copy_(2.5 * dp);
    }
  };
  const double tau = dt;  // the substep length (cost does not depend on it)
  // Godunov state at the faces from the characteristics of direction a
  auto godunov = [&](size_t b, int a, torch::Tensor& dp_star, torch::Tensor& du_star) {
    auto& pb = blocks[b];
    int dim = pb.dims[a];
    auto dp = pb.c2_cell * d[b][IDN];
    auto du = d[b][pb.vel_row[a]] / pb.rho_cell;
    auto wp = dp + pb.rhoc_cell * du;
    auto wm = dp - pb.rhoc_cell * du;
    auto wp_f = upwind5_plus(wp, dim);
    auto wm_f = upwind5_minus(wm, dim);
    dp_star = 0.5 * (wp_f + wm_f);
    du_star = pb.coef[a].inv_rhoc_f * (wp_f - wm_f);
  };
  auto forward_momentum = [&](size_t b, int a) {
    auto& pb = blocks[b];
    int dim = pb.dims[a];
    torch::Tensor dp_star, du_star;
    godunov(b, a, dp_star, du_star);
    auto m = dp_star.size(dim) - 1;
    d[b][pb.vel_row[a]].narrow(dim, 3, m).sub_(tau * div_interior(dp_star, dim, pb.dx[a]));
  };
  auto backward_mass_energy = [&](size_t b, int a) {
    auto& pb = blocks[b];
    int dim = pb.dims[a];
    torch::Tensor dp_star, du_star;
    godunov(b, a, dp_star, du_star);  // the updated momentum, the current pressure
    auto frho = pb.coef[a].rho_f * du_star;
    auto fe = pb.coef[a].h_f * frho;
    auto m = frho.size(dim) - 1;
    d[b][IDN].narrow(dim, 3, m).sub_(tau * div_interior(frho, dim, pb.dx[a]));
    d[b][IPR].narrow(dim, 3, m).sub_(tau * div_interior(fe, dim, pb.dx[a]));
  };
  // FB: centred face means over faces f0 .. f0+m-1 (face f between cells f and f+1)
  auto face_mean_from = [&](const torch::Tensor& x, int dim, int f0, int64_t m) {
    return 0.5 * (x.narrow(dim, f0, m) + x.narrow(dim, f0 + 1, m));
  };
  // FB substep k after one exchange (k = 0 with 3 ghost rows; k = 0, 1 with 4): the
  // forward update covers cells 1+2k..N-2-2k, the backward one cells 2+2k..N-3-2k,
  // so the interior (nghost..N-1-nghost) is exact as long as 2+2k <= nghost.
  auto fb_pressure = [&](size_t b, int a, int k) {  // forward: mass + energy rows
    auto& pb = blocks[b];
    int dim = pb.dims[a];
    auto N = d[b][IDN].size(dim);
    auto frho = face_mean_from(d[b][pb.vel_row[a]], dim, 2 * k, N - 1 - 4 * k);  // faces 2k..N-2-2k
    auto fe = face_mean_from(3.5 * pb.c2_cell, dim, 2 * k, N - 1 - 4 * k) * frho;
    auto m = N - 2 - 4 * k;
    auto dx = pb.dx[a].narrow(dim, 1 + 2 * k, m);
    d[b][IDN].narrow(dim, 1 + 2 * k, m).sub_(tau * (frho.narrow(dim, 1, m) - frho.narrow(dim, 0, m)) / dx);
    d[b][IPR].narrow(dim, 1 + 2 * k, m).sub_(tau * (fe.narrow(dim, 1, m) - fe.narrow(dim, 0, m)) / dx);
  };
  auto fb_momentum = [&](size_t b, int a, int k) {  // backward: momentum from the updated pressure
    auto& pb = blocks[b];
    int dim = pb.dims[a];
    auto N = d[b][IDN].size(dim);
    auto pf = face_mean_from(pb.c2_cell * d[b][IDN], dim, 1 + 2 * k, N - 3 - 4 * k);  // faces 1+2k..N-3-2k
    auto m = N - 4 - 4 * k;
    d[b][pb.vel_row[a]].narrow(dim, 2 + 2 * k, m).sub_(tau * (pf.narrow(dim, 1, m) - pf.narrow(dim, 0, m)) / pb.dx[a].narrow(dim, 2 + 2 * k, m));
  };
  auto forward_k = [&](int k) {
    for (size_t b = 0; b < n; ++b) for (int a = 0; a < 2; ++a) fb ? fb_pressure(b, a, k) : forward_momentum(b, a);
  };
  auto backward_k = [&](int k) {
    for (size_t b = 0; b < n; ++b) for (int a = 0; a < 2; ++a) fb ? fb_momentum(b, a, k) : backward_mass_energy(b, a);
  };
  auto forward = [&] { forward_k(0); };
  auto backward = [&] { backward_k(0); };
  const bool half_valid = fb && nghost >= 4;  // two FB substeps per exchange round
  auto two_substeps = [&] { forward_k(0); backward_k(0); forward_k(1); backward_k(1); };

  ExchangeRounds ex(mesh, d);
  auto interior = [&](size_t b, int row) {
    auto c = mesh->blocks[b]->pcoord;
    return d[b][row].slice(-3, c->kl(), c->ku() + 1).slice(-2, c->jl(), c->ju() + 1).slice(-1, c->il(), c->iu() + 1);
  };
  auto report = [&](const std::string& phase) {
    std::cout << tag << " rank=" << rank << ' ' << phase << " max|d| interior:";
    for (int row : {IDN, IVY, IVZ, IPR}) {
      double m = 0.;
      for (size_t b = 0; b < n; ++b) m = std::max(m, interior(b, row).abs().max().item<double>());
      std::cout << ' ' << row << ':' << m;
    }
    std::cout << std::endl;
  };
  auto check_finite = [&](const char* what) {
    for (size_t b = 0; b < n; ++b)
      TORCH_CHECK(interior(b, IDN).isfinite().all().item<bool>() && interior(b, IVY).isfinite().all().item<bool>() &&
                  interior(b, IVZ).isfinite().all().item<bool>() && interior(b, IPR).isfinite().all().item<bool>(),
                  "nonfinite ", tag, " state (interior) ", what);
  };

  build();
  seed();
  report("seed");
  // eager exchanges first (warm the buffers), then the capture and its bitwise check
  for (int i = 0; i < 3; ++i) ex.eager();
  Tensors reference(n);
  seed();
  ex.eager();
  device_wait(device);
  for (size_t b = 0; b < n; ++b) reference[b] = d[b].clone();
  double exchange_effect = 0.;
  seed();
  for (size_t b = 0; b < n; ++b) exchange_effect = std::max(exchange_effect, (reference[b] - d[b]).abs().max().item<double>());
  TORCH_CHECK(exchange_effect > 0., "the exchange left the seeded field unchanged");
  ex.capture(device);
  double captured_max_diff = -1.;
  if (ex.captured_ok()) {
    seed();
    device_wait(device);
    ex.captured();
    device_wait(device);
    captured_max_diff = 0.;
    for (size_t b = 0; b < n; ++b) captured_max_diff = std::max(captured_max_diff, (d[b] - reference[b]).abs().max().item<double>());
    if (captured_max_diff != 0.)
      ex.capture_status = "failed: replay differs from the eager exchange by " + std::to_string(captured_max_diff);
  }
  const bool cap = ex.captured_ok();
  // FB: the arithmetic captured in a CUDA graph (the gate runs captured), with a
  // bitwise check against the eager arithmetic; one graph for one substep, one for two
  std::string arith_status = fb ? "not attempted" : "n/a";
  double arith_max_diff = -1.;
#ifdef USE_CUDA
  std::unique_ptr<at::cuda::CUDAGraph> arith_graph, half_graph;
  auto capture_arith = [&](auto body) {
    device_wait(device);
    c10::cuda::CUDAGuard device_guard(device);
    auto side = c10::cuda::getStreamFromPool(false, device.index());
    at::cuda::CUDAEvent ready;
    ready.record(c10::cuda::getCurrentCUDAStream(device.index()));
    ready.block(side);
    { c10::cuda::CUDAStreamGuard stream_guard(side); body(); }
    device_wait(device);
    auto graph = std::make_unique<at::cuda::CUDAGraph>();
    c10::cuda::CUDAStreamGuard stream_guard(side);
    graph->capture_begin();
    try { body(); } catch (...) { try { graph->capture_end(); } catch (...) {} throw; }
    graph->capture_end();
    device_wait(device);
    return graph;
  };
  if (fb && device.is_cuda()) {
    try {
      arith_graph = capture_arith([&] { forward(); backward(); });
      if (half_valid) half_graph = capture_arith(two_substeps);
      seed();
      device_wait(device);
      forward(); backward();
      device_wait(device);
      Tensors ref(n);
      for (size_t b = 0; b < n; ++b) ref[b] = d[b].clone();
      seed();
      device_wait(device);
      arith_graph->replay();
      device_wait(device);
      arith_max_diff = 0.;
      for (size_t b = 0; b < n; ++b) arith_max_diff = std::max(arith_max_diff, (d[b] - ref[b]).abs().max().item<double>());
      arith_status = arith_max_diff == 0. ? "ok" : "failed: replay differs from the eager arithmetic by " + std::to_string(arith_max_diff);
    } catch (const c10::Error& e) {
      arith_status = std::string("failed: ") + e.what_without_backtrace();
    } catch (const std::exception& e) {
      arith_status = std::string("failed: ") + e.what();
    }
  } else if (fb) {
    arith_status = "unavailable: device is not cuda";
  }
#else
  if (fb) arith_status = "unavailable: built without CUDA";
#endif
  const bool arith_cap = arith_status == "ok";
  // the substeps
  auto substep_2x = [&] { forward(); ex.round(); backward(); ex.round(); };
  auto substep_1x = [&] { forward(); backward(); ex.round(); };
  auto substep_2x_eager = [&] { forward(); ex.eager(); backward(); ex.eager(); };
  seed();
  for (int i = 0; i < 3; ++i) substep_2x();
  device_wait(device);
  report("after 3 warm substeps (2 exchanges)");
  check_finite("after the warm substeps");
  for (int i = 0; i < samples; ++i) timing.measure("b_build", device, build);
  for (int i = 0; i < samples; ++i) timing.measure("exchange_eager", device, [&] { ex.eager(); });
  if (cap) for (int i = 0; i < samples; ++i) timing.measure("exchange_captured", device, [&] { ex.captured(); });
  seed();
  for (int i = 0; i < samples; ++i) timing.measure("b_compute", device, [&] { forward(); backward(); });
  report("after timed compute");
  seed();
  for (int i = 0; i < samples; ++i) timing.measure("b_substep_2x", device, substep_2x);
  report("after timed substeps (2 exchanges)");
  check_finite("after the timed substeps");
  seed();
  for (int i = 0; i < samples; ++i) timing.measure("b_substep_1x", device, substep_1x);
  seed();
  for (int i = 0; i < samples; ++i) timing.measure("b_substep_2x_eager", device, substep_2x_eager);
  report("after timed eager-exchange substeps");
  if (fb) {
#ifdef USE_CUDA
    if (arith_cap) {
      seed();
      for (int i = 0; i < samples; ++i) timing.measure("fb_compute_captured", device, [&] { arith_graph->replay(); });
      seed();
      for (int i = 0; i < samples; ++i) timing.measure("fb_substep_1x_captured", device, [&] { arith_graph->replay(); ex.round(); });
      report("after timed captured-arithmetic substeps (1 exchange)");
      check_finite("after the captured-arithmetic substeps");
    }
    if (half_valid) {
      seed();
      for (int i = 0; i < samples; ++i) timing.measure("fb_two_substeps_1x", device, [&] { two_substeps(); ex.round(); });
      if (arith_cap) {
        seed();
        for (int i = 0; i < samples; ++i) timing.measure("fb_two_substeps_1x_captured", device, [&] { half_graph->replay(); ex.round(); });
      }
      report("after timed two-substeps-per-exchange rounds");
      check_finite("after the two-substep rounds");
    }
#endif
  }
  check_finite("at the end");

  auto mean = [&](const char* k) {
    auto it = timing.samples.find(k);
    return it == timing.samples.end() ? -1. : it->second.seconds / it->second.count;
  };
  const double stage = mean("control_native_stage"), once = mean("b_build"), compute = mean("b_compute"),
               ex_eager = mean("exchange_eager"), ex_cap = mean("exchange_captured"),
               sub2 = mean("b_substep_2x"), sub1 = mean("b_substep_1x"), sub2e = mean("b_substep_2x_eager");
  // the bound: T_sub <= 4 (rho T_stage / S - T_stage - T_once) / (3 n), rho 3.0, S 1.5
  auto bound = [&](double t_once, int nsub) { return 4. * (3.0 * stage / 1.5 - stage - t_once) / (3. * nsub); };
  const double b11 = bound(once, 11), b11_04 = bound(0.4e-3, 11), b12 = bound(once, 12);
  std::filesystem::create_directories(output);
  std::ofstream f(output / ("rank-" + std::to_string(rank) + ".json"));
  f << std::setprecision(17) << "{\"rank\":" << rank << ",\"device\":\"" << device.str()
    << "\",\"probe\":\"" << (fb ? "fb" : "variant_b") << "\",\"local_blocks\":" << n << ",\"nghost\":" << nghost
    << ",\"samples\":" << samples
    << ",\"control_stage_seconds\":" << stage << ",\"b_build_seconds\":" << once
    << ",\"b_compute_seconds\":" << compute
    << ",\"exchange_eager_seconds\":" << ex_eager << ",\"exchange_captured_seconds\":" << ex_cap
    << ",\"capture_status\":\"" << ex.capture_status << "\",\"captured_max_diff\":" << captured_max_diff
    << ",\"exchange_effect_max\":" << exchange_effect
    << ",\"substep_exchange_mode\":\"" << (cap ? "captured" : "eager") << "\""
    << ",\"b_substep_2x_seconds\":" << sub2 << ",\"b_substep_1x_seconds\":" << sub1
    << ",\"b_substep_2x_eager_seconds\":" << sub2e
    << ",\"bound_n11_seconds\":" << b11 << ",\"bound_n11_tonce_0p4ms_seconds\":" << b11_04
    << ",\"bound_n12_seconds\":" << b12
    << ",\"arith_capture_status\":\"" << arith_status << "\",\"arith_max_diff\":" << arith_max_diff
    << ",\"half_valid\":" << (half_valid ? "true" : "false")
    << ",\"fb_compute_captured_seconds\":" << mean("fb_compute_captured")
    << ",\"fb_substep_1x_captured_seconds\":" << mean("fb_substep_1x_captured")
    << ",\"fb_two_substeps_1x_seconds\":" << mean("fb_two_substeps_1x")
    << ",\"fb_two_substeps_1x_captured_seconds\":" << mean("fb_two_substeps_1x_captured") << "}\n";
  f.close();
  std::cout << std::setprecision(6) << tag << " rank=" << rank << " blocks=" << n << " nghost=" << nghost
            << " T_stage=" << stage << " s T_once=" << once << " s compute=" << compute
            << " s exchange eager=" << ex_eager << " s captured=" << (cap ? std::to_string(ex_cap) : std::string("n/a"))
            << " s (" << ex.capture_status << ", max|diff| " << captured_max_diff << ")"
            << " | T_sub 2 exchanges (gating, " << (cap ? "captured" : "eager") << ")=" << sub2
            << " s, 1 exchange (non-gating)=" << sub1 << " s, 2 eager exchanges=" << sub2e
            << " s | bound n 11: " << b11 << " s (T_once 0.4 ms: " << b11_04 << " s), n 12: " << b12 << " s -> "
            << (sub2 <= b11 ? "PASS" : "FAIL") << " at n 11" << std::endl;
  if (fb)
    std::cout << std::setprecision(6) << "FB probe rank=" << rank << " captured arithmetic: " << arith_status
              << " (max|diff| " << arith_max_diff << ") compute=" << mean("fb_compute_captured")
              << " s | 1 exchange per substep: captured=" << mean("fb_substep_1x_captured") << " s, eager=" << sub1
              << " s | 1 exchange per 2 substeps (nghost>=4: " << (half_valid ? "valid" : "n/a") << "): captured="
              << mean("fb_two_substeps_1x_captured") << " s per 2, eager=" << mean("fb_two_substeps_1x") << " s per 2" << std::endl;
}

}  // namespace snap::lane_b
