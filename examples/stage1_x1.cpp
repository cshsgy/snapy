// stage1_x1: moist Jupiter cubed-sphere driver for Stage 1 / X1 of the
// sound-wave design round (local harness; never pushed). It is run_hydro.cpp's
// moist adiabatic column on a Mesh of six panels, plus: the reference column
// for dynamics/perturbation (as bryan.cpp does), a per-step report of which
// bound set dt and its argmin cell, retry counting and wall time per simulated
// day. Usage: stage1_x1.release -i deck.yaml [-r restart] ; env
// STAGE1_DIAG_EVERY (default 10), STAGE1_SUMMARY (json path).
#include <kintera/constants.h>
#include <snap/snap.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <kintera/kinetics/kinetics.hpp>
#include <kintera/thermo/thermo.hpp>
#include <limits>
#include <memory>
#include <snap/hydro/flux_positivity.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/hydro/reference_column.hpp>
#include <snap/mesh/mesh.hpp>
#include <string>
#include <vector>

#include "command_line.hpp"

using namespace snap;

namespace {
struct Bound {
  double dt = std::numeric_limits<double>::infinity();
  int block = -1, panel = -1, k = -1, j = -1, i = -1;
};

// min and argmin of a (nc3,nc2,nc1) field restricted to the owned cells
Bound min_arg(torch::Tensor field, MeshBlock const& b, int ib, int panel) {
  auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
  auto f = field.index(sl).contiguous();
  auto flat = f.flatten();
  auto idx = flat.argmin().item<int64_t>();
  Bound r;
  r.dt = flat[idx].item<double>();
  int n2 = f.size(1), n1 = f.size(2);
  r.k = idx / (n2 * n1);
  r.j = (idx / n1) % n2;
  r.i = idx % n1;
  r.block = ib;
  r.panel = panel;
  return r;
}
}  // namespace

int main(int argc, char** argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  auto cli = CommandLine::ParseArguments(argc, argv);
  if (!cli) return 0;
  auto infile = std::string(cli->input_filename);
  auto config = YAML::LoadFile(infile);
  auto Ps = config["problem"]["Ps"].as<double>(1.e5);
  auto Ts = config["problem"]["Ts"].as<double>(300.);
  auto Tmin = config["problem"]["Tmin"].as<double>(200.);
  auto grav = -config["forcing"]["const-gravity"]["grav1"].as<double>();
  double vsed_max = 0.;
  if (config["sedimentation"] && config["sedimentation"]["const-vsed"])
    for (auto it : config["sedimentation"]["const-vsed"])
      vsed_max = std::max(vsed_max, std::abs(it.second.as<double>()));
  int corner_every = std::getenv("STAGE1_CORNER_EVERY")
                         ? std::atoi(std::getenv("STAGE1_CORNER_EVERY"))
                         : 0;
  int max_retries = std::getenv("STAGE1_MAX_RETRIES")
                        ? std::atoi(std::getenv("STAGE1_MAX_RETRIES"))
                        : -1;
  // X6 (ii) diagnostic only: STAGE1_DAMP=alpha,nlev,bottom|top relaxes u1 in
  // the lowest (or highest) nlev interior levels by (1 - alpha) after every
  // accepted step; a probe of where the mode lives, never a model change
  double damp_alpha = 0.;
  int damp_nlev = 0;
  bool damp_top = false;
  if (char const* dmp = std::getenv("STAGE1_DAMP")) {
    std::string spec(dmp);
    auto c1 = spec.find(','), c2 = spec.rfind(',');
    damp_alpha = std::stod(spec.substr(0, c1));
    damp_nlev = std::stoi(spec.substr(c1 + 1, c2 - c1 - 1));
    damp_top = spec.substr(c2 + 1) == "top";
  }
  int diag_every = std::getenv("STAGE1_DIAG_EVERY")
                       ? std::atoi(std::getenv("STAGE1_DIAG_EVERY"))
                       : 10;
  std::string summary_path =
      std::getenv("STAGE1_SUMMARY") ? std::getenv("STAGE1_SUMMARY") : "";

  auto opts = MeshOptionsImpl::from_yaml(infile);
  auto mesh = Mesh(opts);
  torch::Device device(torch::kCPU);
  if (torch::cuda::is_available() &&
      opts->block()->layout()->device() == "cuda") {
    int id = opts->block()->layout()->device_id();
    if (id < 0) id = 0;
    device = torch::Device(torch::kCUDA, id);
    std::cout << "Running on CUDA " << id << std::endl;
  }
  for (auto& b : mesh->blocks) b->to(device);
  size_t nb = mesh->blocks.size();
  std::cout << "blocks=" << nb << std::endl;

  // moist adiabatic column from block 0's thermo (all panels share the radial
  // grid)
  auto b0 = mesh->blocks[0];
  auto pcoord0 = b0->pcoord;
  auto peos = b0->phydro->peos;
  auto m = b0->named_modules()["hydro.eos.thermo"];
  auto thermo_y = std::dynamic_pointer_cast<kintera::ThermoYImpl>(m);
  TORCH_CHECK(thermo_y, "hydro.eos.thermo is not a ThermoY");
  int ny = thermo_y->options->species().size() - 1;
  int nvar = peos->nvar();
  int nc1 = pcoord0->x1v.size(0);
  int il = pcoord0->il(), iu = pcoord0->iu();
  kintera::ThermoX thermo_x(thermo_y->options);
  thermo_x->to(device);
  auto dopt = torch::TensorOptions().dtype(torch::kDouble).device(device);
  auto temp = Ts * torch::ones({1, 1}, dopt);
  auto pres = Ps * torch::ones({1, 1}, dopt);
  auto xfrac = torch::zeros({1, 1, 1 + ny}, dopt);
  for (int s = 1; s <= ny; ++s) {
    auto name = thermo_y->options->species()[s];
    xfrac.select(2, s) = config["problem"]["x" + name].as<double>(0.);
  }
  xfrac.select(2, 0) = 1. - xfrac.narrow(-1, 1, ny).sum(-1);
  auto dz = pcoord0->dx1f[il].item<double>();
  thermo_x->extrapolate_dz(
      temp, pres, xfrac,
      kintera::ExtrapOptions().dz(dz / 2.).grav(grav).ds_dz(0.));
  std::vector<double> col_p(nc1, 0.), col_rho(nc1, 0.), col_T(nc1, 0.);
  std::vector<std::vector<double>> col_Y(ny, std::vector<double>(nc1, 0.));
  auto store = [&](int i) {
    auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});
    col_p[i] = pres.item<double>();
    col_rho[i] = thermo_x->compute("V->D", {conc}).item<double>();
    col_T[i] = temp.item<double>();
    auto Y = thermo_x->compute("X->Y", {xfrac}).cpu();
    for (int s = 0; s < ny; ++s) col_Y[s][i] = Y[s][0][0].item<double>();
  };
  int i = il;
  for (; i <= iu; ++i) {
    store(i);
    if ((temp < Tmin).any().item<double>()) break;
    dz = pcoord0->dx1v[i + 1].item<double>();
    thermo_x->extrapolate_dz(
        temp, pres, xfrac,
        kintera::ExtrapOptions().dz(dz).grav(grav).ds_dz(0.));
  }
  for (; i <= iu; ++i) {
    auto mu = (thermo_x->mu * xfrac).sum(-1);
    dz = pcoord0->dx1v[i].item<double>();
    pres *= exp(-grav * mu * dz / (kintera::constants::Rgas * temp));
    store(i);
  }
  int nlev = iu - il + 1;
  if (std::getenv("STAGE1_DUMP_COLUMN")) {
    // write the state-derived reference column as JSON and stop
    std::ofstream js(std::getenv("STAGE1_DUMP_COLUMN"));
    auto z = pcoord0->x1v.cpu();
    js << std::setprecision(10) << "{\"pressure\":" << Ps
       << ",\"x1min\":" << pcoord0->x1f[il].item<double>() << ",\"height\":[";
    for (int ii = 0; ii < nlev; ++ii)
      js << (ii ? "," : "") << z[il + ii].item<double>();
    js << "],\"temperature\":[";
    for (int ii = 0; ii < nlev; ++ii) js << (ii ? "," : "") << col_T[il + ii];
    js << "],\"pressure_c\":[";
    for (int ii = 0; ii < nlev; ++ii) js << (ii ? "," : "") << col_p[il + ii];
    js << "],\"mass_fractions\":{";
    for (int s = 0; s < ny; ++s) {
      js << (s ? "," : "") << "\"" << thermo_y->options->species()[s + 1]
         << "\":[";
      for (int ii = 0; ii < nlev; ++ii)
        js << (ii ? "," : "") << col_Y[s][il + ii];
      js << "]";
    }
    js << "}}\n";
    std::cout << "column dumped to " << std::getenv("STAGE1_DUMP_COLUMN")
              << std::endl;
    CommandLine::Destroy();
    return 0;
  }
  std::cout << "column: Ts=" << Ts << " Ps=" << Ps << " levels=" << nlev
            << " T[il]=" << col_T[il] << " T[iu]=" << col_T[iu]
            << " p[iu]=" << col_p[iu] << std::endl;

  MeshVariables vars(nb);
  std::vector<int> panels(nb, 0);
  for (size_t ib = 0; ib < nb; ++ib) {
    auto b = mesh->blocks[ib];
    auto c = b->pcoord;
    int nc3 = c->x3v.size(0), nc2 = c->x2v.size(0);
    auto w = torch::zeros({nvar, nc3, nc2, nc1}, dopt);
    for (int ii = il; ii <= iu; ++ii) {
      w[IPR].select(2, ii).fill_(col_p[ii]);
      w[IDN].select(2, ii).fill_(col_rho[ii]);
      for (int s = 0; s < ny; ++s) w[ICY + s].select(2, ii).fill_(col_Y[s][ii]);
    }
    w[IVX] += 0.01 * torch::rand_like(w[IVX]);
    w[IVY] += 0.01 * torch::rand_like(w[IVY]);
    vars[ib]["hydro_w"] = w;
    // STAGE1_LOAD_W: a saved state (hydro_w of every block) replaces the column
    if (char const* lp = std::getenv("STAGE1_LOAD_W")) {
      static std::vector<torch::Tensor> saved;
      if (saved.empty()) torch::load(saved, lp);
      TORCH_CHECK(saved.size() == nb, "STAGE1_LOAD_W: block count mismatch");
      vars[ib]["hydro_w"] = saved[ib].to(device).to(w.dtype());
    }
    panels[ib] = b->get_layout()->panel_of(b->options->layout()->rank());
    if (b->phydro->options->perturbation()) {
      auto rc = std::make_shared<ReferenceColumnOptionsImpl>();
      rc->pressure = Ps;
      auto z = c->x1v.narrow(0, il, nlev).cpu();
      for (int ii = 0; ii < nlev; ++ii) {
        rc->height.push_back(z[ii].item<double>());
        rc->temperature.push_back(col_T[il + ii]);
      }
      for (int s = 0; s < ny; ++s) {
        auto& colY = rc->mass_fractions[thermo_y->options->species()[s + 1]];
        for (int ii = 0; ii < nlev; ++ii) colY.push_back(col_Y[s][il + ii]);
      }
      b->phydro->options->refcol() = rc;
    }
  }
  double t = mesh->initialize(vars, cli->restart_filename);
  // STAGE1_CHEMISTRY=0 leaves the kinetics out (the EOS saturation adjustment
  // still runs); at e016c954 the kinetics step mixes the FP64 phase thermo
  // with an FP32 perturbation state and aborts, so the arms run without it
  bool chemistry = !(std::getenv("STAGE1_CHEMISTRY") &&
                     std::atoi(std::getenv("STAGE1_CHEMISTRY")) == 0);
  if (chemistry)
    mesh->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(infile));
  std::cout << "chemistry=" << (chemistry ? "on" : "off") << std::endl;
  // positivity census slots (reserved here, outside any CUDA graph capture)
  bool census = std::getenv("STAGE1_POS_CENSUS") != nullptr;
  if (census)
    for (auto& b : mesh->blocks) {
      auto w = vars[0].at("hydro_w");
      auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
      int n1 = w[0].index(sl).size(2);
      stage1_pos_census_reserve(b->options->layout()->rank(), ny, n1, device);
    }
  auto print_census = [&](char const* when) {
    if (!census) return;
    for (auto& b : mesh->blocks) {
      int rank = b->options->layout()->rank();
      auto acc = stage1_pos_census(rank);
      if (!acc.defined()) continue;
      auto a = acc.cpu();
      auto rows = a.sum(1);
      for (int n = 0; n < rows.size(0); ++n) {
        auto c = rows[n].item<int64_t>();
        if (c == 0) continue;
        auto lv = a[n];
        auto nz = lv.nonzero().flatten();
        std::cout << "POSCENSUS " << when << " rank=" << rank
                  << " panel=" << b->get_layout()->panel_of(rank)
                  << " species=" << thermo_y->options->species()[n + 1]
                  << " severe=" << c << " i_min=" << nz[0].item<int64_t>()
                  << " i_max=" << nz[-1].item<int64_t>()
                  << " i_peak=" << lv.argmax().item<int64_t>()
                  << " peak=" << lv.max().item<int64_t>() << std::endl;
      }
    }
  };
  // STAGE1_TIMING=1 (X13/X4 single-GPU parts): per-stage, dt-reduction and
  // 6-block hydro_u exchange times, host-timed with a device sync around each
  bool timing = std::getenv("STAGE1_TIMING") &&
                std::atoi(std::getenv("STAGE1_TIMING")) != 0;
  std::vector<double> t_stage;
  double t_dt = 0., t_exch = 0.;
  int64_t ncells = 0;
  for (auto& b : mesh->blocks) {
    auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
    ncells += vars[0].at("hydro_w")[0].index(sl).numel();
  }
  auto sync = [&] {
    if (device.is_cuda()) torch::cuda::synchronize();
  };
  if (cli->restart_filename == nullptr) mesh->make_outputs(vars, t);

  auto pintg = b0->pintg;
  double cfl = pintg->options->cfl();
  bool filter = b0->phydro->options->acoustic_filter();
  auto icorr = b0->phydro->options->icorr();
  int scheme = icorr ? icorr->scheme() : 0;
  double adv = icorr ? cfl / icorr->advection_cfl() : 0.;
  std::cout << "cfl=" << cfl << " filter=" << filter << " scheme=" << scheme
            << " vsed_max=" << vsed_max << " diag_every=" << diag_every
            << std::endl;

  int cycle = b0->cycle, retries = 0, steps = 0;
  double t0 = t, wall = 0.;
  std::map<std::string, int> bound_count;
  print_census("init");  // limiter passes before the first step, if any
  while (!pintg->stop(cycle, t)) {
    auto c0 = std::chrono::steady_clock::now();
    if (timing) sync();
    double dt = mesh->max_time_step(vars);
    if (timing) {
      sync();
      t_dt +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - c0)
              .count();
    }
    if (diag_every > 0 && cycle % diag_every == 0) {
      Bound best[4];
      const char* names[4] = {"x1", "x2", "x3", "settle"};
      for (size_t ib = 0; ib < nb; ++ib) {
        auto b = mesh->blocks[ib];
        auto w = vars[ib]["hydro_w"];
        auto cs = b->phydro->peos->sound_speed(w);
        auto c = b->pcoord;
        torch::Tensor d1 =
            (icorr && (scheme & 1)) ? w[IVX].abs() * adv : w[IVX].abs() + cs;
        torch::Tensor d2 = (icorr && ((scheme >> 1) & 1)) ? w[IVY].abs() * adv
                                                          : w[IVY].abs() + cs;
        torch::Tensor d3 = (icorr && ((scheme >> 2) & 1)) ? w[IVZ].abs() * adv
                                                          : w[IVZ].abs() + cs;
        Bound r[4];
        r[0] = min_arg(cfl * c->center_width1() / d1, b, ib, panels[ib]);
        r[1] = min_arg(cfl * c->center_width2() / d2, b, ib, panels[ib]);
        r[2] = min_arg(cfl * c->center_width3() / d3, b, ib, panels[ib]);
        if (filter && vsed_max > 0.) {
          double base = .7;  // three active directions
          double fac = cfl > base ? base : cfl;
          r[3] = min_arg(fac * c->center_width1() / (w[IVX].abs() + vsed_max),
                         b, ib, panels[ib]);
        }
        for (int q = 0; q < 4; ++q)
          if (r[q].dt < best[q].dt) best[q] = r[q];
      }
      int which = 0;
      for (int q = 1; q < 4; ++q)
        if (best[q].dt < best[which].dt) which = q;
      bound_count[names[which]]++;
      std::cout << std::setprecision(10) << "DIAG cycle=" << cycle << " t=" << t
                << " dt=" << dt << " bound=" << names[which]
                << " block=" << best[which].block
                << " panel=" << best[which].panel << " kji=(" << best[which].k
                << "," << best[which].j << "," << best[which].i << ")"
                << " dt_x1=" << best[0].dt << " dt_x2=" << best[1].dt
                << " dt_x3=" << best[2].dt << " dt_settle=" << best[3].dt
                << " retries=" << retries << std::endl;
    }
    mesh->print_cycle_info(vars, t, dt);
    if (timing && t_stage.empty()) t_stage.assign(pintg->stages.size(), 0.);
    for (int stage = 0; stage < pintg->stages.size(); ++stage) {
      auto s0 = std::chrono::steady_clock::now();
      mesh->forward(vars, dt, stage);
      if (timing) {
        sync();
        t_stage[stage] +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - s0)
                .count();
      }
    }
    if (timing) {  // one ghost exchange of hydro_u over the process's six
                   // blocks through the mesh's own protocol (worker pool,
                   // two-phase cubed-sphere sync)
      auto e0 = std::chrono::steady_clock::now();
      mesh->exchange_ghost_zones(vars, kConserved);
      sync();
      t_exch +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - e0)
              .count();
    }
    int err = mesh->check_redo(vars);
    if (device.is_cuda()) torch::cuda::synchronize();
    wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0)
                .count();
    if (err > 0) {
      ++retries;
      if (retries == 1) {
        // the state just before the first retry (check_redo restored the
        // pre-step hydro_u and recomputed hydro_w, meshblock_redo.cpp L74-80):
        // the column holding the largest |u1|, with u1, T, p and the vapour
        // mass fractions per level, and each block's VIC clamp residual
        int best_ib = -1, bk = 0, bj = 0;
        double best_u = -1.;
        for (size_t ib = 0; ib < mesh->blocks.size(); ++ib) {
          auto& b = mesh->blocks[ib];
          auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
          auto u1 = vars[ib].at("hydro_w")[IVX].index(sl).abs().contiguous();
          auto flat = u1.flatten();
          auto idx = flat.argmax().item<int64_t>();
          double v = flat[idx].item<double>();
          if (v > best_u) {
            best_u = v;
            best_ib = ib;
            int n2 = u1.size(1), n1 = u1.size(2);
            bk = idx / (n2 * n1);
            bj = (idx / n1) % n2;
          }
        }
        auto& b = mesh->blocks[best_ib];
        auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
        auto sl4 = sl;  // the channel dim stays whole
        sl4.insert(sl4.begin(), torch::indexing::Slice());
        auto w = vars[best_ib].at("hydro_w").index(sl4);
        auto T = b->phydro->peos->compute("W->T", {w.to(torch::kDouble)});
        auto col = w.select(1, bk).select(1, bj).cpu().to(torch::kDouble);
        auto Tc = T.select(0, bk).select(0, bj).cpu();
        auto x1v = b->pcoord->x1v.narrow(0, il, nlev).cpu();
        std::vector<int> vap;
        for (int sp = 0; sp < ny; ++sp) {
          auto const& nm = thermo_y->options->species()[sp + 1];
          if (nm == "H2O" || nm == "NH3" || nm == "H2S") vap.push_back(sp);
        }
        std::cout << "CORNER first-retry cycle=" << cycle << " dt=" << dt
                  << " panel=" << panels[best_ib] << " k=" << bk << " j=" << bj
                  << " max|u1|=" << best_u << std::endl;
        for (size_t ib = 0; ib < mesh->blocks.size(); ++ib) {
          auto pc = mesh->blocks[ib]->phydro->picorr;
          if (pc && pc->clamp_residual().defined())
            std::cout << "CORNER clamp panel=" << panels[ib] << " residual="
                      << pc->clamp_residual()
                             .cpu()
                             .to(torch::kDouble)
                             .max()
                             .item<double>()
                      << std::endl;
        }
        std::cout << "CORNER level x1v u1 T p";
        for (int sp : vap)
          std::cout << " Y_" << thermo_y->options->species()[sp + 1];
        std::cout << std::endl;
        for (int ii = 0; ii < nlev; ++ii) {
          std::cout << "CORNER " << ii << " " << x1v[ii].item<double>() << " "
                    << col[IVX][ii].item<double>() << " "
                    << Tc[ii].item<double>() << " "
                    << col[IPR][ii].item<double>();
          for (int sp : vap)
            std::cout << " " << col[ICY + sp][ii].item<double>();
          std::cout << std::endl;
        }
      }
      continue;
    }
    if (err < 0) break;
    ++cycle;
    ++steps;
    mesh->set_cycle(cycle);
    t += dt;
    if (std::getenv("STAGE1_MAXU")) {
      double maxu1 = 0., maxvh = 0.;
      for (size_t ib = 0; ib < mesh->blocks.size(); ++ib) {
        auto sl = mesh->blocks[ib]->part({0, 0, 0},
                                         PartOptions().exterior(false).ndim(3));
        auto w = vars[ib].at("hydro_w");
        maxu1 = std::max(maxu1, w[IVX].index(sl).abs().max().item<double>());
        maxvh = std::max(maxvh,
                         std::max(w[IVY].index(sl).abs().max().item<double>(),
                                  w[IVZ].index(sl).abs().max().item<double>()));
      }
      std::cout << "MAXU cycle=" << cycle << " maxu1=" << maxu1
                << " maxvh=" << maxvh << " dt=" << dt
                << " dt_adv1=" << 3000. / std::max(maxu1, 1e-30) << std::endl;
    }
    if (steps <= 3) print_census(("cycle" + std::to_string(steps)).c_str());
    mesh->make_outputs(vars, t);
    if (damp_alpha > 0. && damp_nlev > 0) {
      for (size_t ib = 0; ib < mesh->blocks.size(); ++ib) {
        auto& b = mesh->blocks[ib];
        auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
        int lo = damp_top ? iu - damp_nlev + 1 : il;
        for (char const* key : {"hydro_u", "hydro_w"}) {
          auto row = vars[ib].at(key)[IVX].index({sl[0], sl[1]});
          row.narrow(-1, lo, damp_nlev).mul_(1. - damp_alpha);
        }
      }
    }
    if (corner_every > 0 && steps % corner_every == 0) {
      // X6 metric: per panel, max |u1| in the bottom 4 levels of the 4 corner
      // columns vs the rest of the panel, plus the VIC clamp residual
      for (size_t ib = 0; ib < mesh->blocks.size(); ++ib) {
        auto& b = mesh->blocks[ib];
        auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
        auto u1 = vars[ib].at("hydro_w")[IVX].index(sl).abs().narrow(2, 0, 4);
        int n3 = u1.size(0), n2 = u1.size(1);
        auto cm = torch::zeros_like(u1);
        for (int k : {0, n3 - 1})
          for (int j : {0, n2 - 1}) cm[k][j].fill_(1.);
        double corner = (u1 * cm).max().item<double>();
        double interior = (u1 * (1. - cm)).max().item<double>();
        double clamp = -1.;
        auto pc = b->phydro->picorr;
        if (pc && pc->clamp_residual().defined())
          clamp = pc->clamp_residual()
                      .cpu()
                      .to(torch::kDouble)
                      .max()
                      .item<double>();
        std::cout << "CORNERMET cycle=" << cycle << " t=" << t
                  << " panel=" << panels[ib] << " corner_u1=" << corner
                  << " interior_u1=" << interior << " clamp=" << clamp
                  << " retries=" << retries << std::endl;
      }
    }
    if (max_retries >= 0 && retries > max_retries) {
      std::cout << "STOP retries " << retries << " > " << max_retries
                << std::endl;
      break;
    }
    if (steps % 50 == 0)
      std::cout << "WALL steps=" << steps << " retries=" << retries
                << " t=" << t << " wall_s=" << wall
                << " wall_per_simday=" << wall / ((t - t0) / 86400.)
                << std::endl;
  }
  if (timing && steps > 0) {
    std::cout << "TIMING cells=" << ncells << " steps=" << steps
              << " stage_ms=[";
    for (size_t i = 0; i < t_stage.size(); ++i)
      std::cout << (i ? "," : "") << 1e3 * t_stage[i] / (steps + retries);
    std::cout << "] step_ms=" << 1e3 * wall / (steps + retries)
              << " dt_ms=" << 1e3 * t_dt / (steps + retries)
              << " exch6_ms=" << 1e3 * t_exch / (steps + retries)
              << " us_per_cell_step=" << 1e6 * wall / (steps + retries) / ncells
              << std::endl;
  }
  print_census("end");
  {  // the limiter's own cumulative counters (theta < 1 hits, severe)
    int64_t hits = 0, severe = 0;
    for (auto& b : mesh->blocks) {
      hits += b->phydro->positivity_hits().cpu().item<int64_t>();
      severe += b->phydro->positivity_severe().cpu().item<int64_t>();
    }
    std::cout << "POSHITS hits=" << hits << " severe=" << severe << std::endl;
  }
  int status = mesh->finalize(vars, t);
  double simdays = (t - t0) / 86400.;
  if (char const* sp = std::getenv("STAGE1_SAVE_W")) {
    std::vector<torch::Tensor> out;
    for (size_t ib = 0; ib < mesh->blocks.size(); ++ib)
      out.push_back(vars[ib].at("hydro_w").cpu().contiguous());
    torch::save(out, sp);
    std::cout << "SAVED hydro_w of " << out.size() << " blocks to " << sp
              << std::endl;
  }
  std::cout << "SUMMARY steps=" << steps << " retries=" << retries
            << " t_end=" << t << " sim_s=" << (t - t0) << " wall_s=" << wall
            << " wall_per_simday=" << (simdays > 0 ? wall / simdays : 0.)
            << " mean_dt=" << (steps ? (t - t0) / steps : 0.) << std::endl;
  if (!summary_path.empty()) {
    std::ofstream js(summary_path);
    js << std::setprecision(12) << "{\"steps\":" << steps
       << ",\"retries\":" << retries << ",\"t_end\":" << t
       << ",\"sim_s\":" << (t - t0) << ",\"wall_s\":" << wall
       << ",\"wall_per_simday\":" << (simdays > 0 ? wall / simdays : 0.)
       << ",\"mean_dt\":" << (steps ? (t - t0) / steps : 0.)
       << ",\"cfl\":" << cfl << ",\"filter\":" << filter
       << ",\"bound_counts\":{";
    bool first = true;
    for (auto& kv : bound_count) {
      js << (first ? "" : ",") << "\"" << kv.first << "\":" << kv.second;
      first = false;
    }
    js << "},\"column\":{\"pressure\":" << Ps << ",\"height\":[";
    auto zc = pcoord0->x1v.cpu();
    for (int ii = 0; ii < nlev; ++ii)
      js << (ii ? "," : "") << zc[il + ii].item<double>();
    js << "],\"temperature\":[";
    for (int ii = 0; ii < nlev; ++ii) js << (ii ? "," : "") << col_T[il + ii];
    js << "],\"pressure_c\":[";
    for (int ii = 0; ii < nlev; ++ii) js << (ii ? "," : "") << col_p[il + ii];
    js << "],\"mass_fractions\":{";
    for (int s = 0; s < ny; ++s) {
      js << (s ? "," : "") << "\"" << thermo_y->options->species()[s + 1]
         << "\":[";
      for (int ii = 0; ii < nlev; ++ii)
        js << (ii ? "," : "") << col_Y[s][il + ii];
      js << "]";
    }
    js << "}}}\n";
  }
  CommandLine::Destroy();
  return status;
}
