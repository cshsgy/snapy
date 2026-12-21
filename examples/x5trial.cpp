// X5 B trial (sound-wave Stage 2, Xi 1797809218): one simulated day of the
// six-panel moist Jupiter deck in one process, control rk3s4 or the multirate
// step (integration.multirate), with per-step stage timing, retries, the
// mass/energy totals and the X6 corner metric (bottom 4 levels, panel corner
// columns vs the rest). Usage: x5trial.release -i deck.yaml ; env X5T_TLIM
// (simulated seconds, default integration.tlim), X5T_NLIM (max accepted
// steps, default integration.nlim), X5T_MAX_RETRIES (stop after, default 400).
#include <kintera/constants.h>
#include <snap/snap.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <kintera/thermo/thermo.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/mesh.hpp>
#include <string>
#include <vector>

#include "command_line.hpp"

using namespace snap;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  auto cli = CommandLine::ParseArguments(argc, argv);
  if (!cli) return 0;
  auto infile = std::string(cli->input_filename);
  auto config = YAML::LoadFile(infile);
  double Ps = config["problem"]["Ps"].as<double>();
  double Ts = config["problem"]["Ts"].as<double>();
  double Tmin = config["problem"]["Tmin"].as<double>();
  double tlim = std::getenv("X5T_TLIM")
                    ? std::atof(std::getenv("X5T_TLIM"))
                    : config["integration"]["tlim"].as<double>();
  int nlim = std::getenv("X5T_NLIM") ? std::atoi(std::getenv("X5T_NLIM"))
                                     : config["integration"]["nlim"].as<int>();
  int max_retries = std::getenv("X5T_MAX_RETRIES")
                        ? std::atoi(std::getenv("X5T_MAX_RETRIES"))
                        : 400;

  auto opts = MeshOptionsImpl::from_yaml(infile);
  torch::Device device(torch::kCPU);
  if (torch::cuda::is_available() &&
      opts->block()->layout()->device() == "cuda") {
    int id = opts->block()->layout()->device_id();
    if (id < 0) id = 0;
    device = torch::Device(torch::kCUDA, id);
  }
  Mesh mesh(opts);
  for (auto& b : mesh->blocks) b->to(device);
  auto sync = [&] {
    if (device.is_cuda()) torch::cuda::synchronize();
  };
  int nb = mesh->blocks.size();
  auto b0 = mesh->blocks[0];
  auto pcoord0 = b0->pcoord;
  auto peos = b0->phydro->peos;
  double grav = -b0->phydro->options->grav()->grav1();
  auto thermo_y = b0->thermo();
  TORCH_CHECK(thermo_y, "the EOS has no thermo");
  int ny = thermo_y->options->species().size() - 1;
  int nvar = peos->nvar();
  int nc1 = pcoord0->x1v.size(0);
  int il = pcoord0->il(), iu = pcoord0->iu();

  // the moist hydrostatic column (as stage1_x1.cpp on sihe/stage1-x1)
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
  double dz = pcoord0->dx1f[il].item<double>();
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
  std::cout << "column: Ts=" << Ts << " Ps=" << Ps << " T[il]=" << col_T[il]
            << " T[iu]=" << col_T[iu] << " p[iu]=" << col_p[iu] << std::endl;

  MeshVariables vars(nb);
  int64_t ncells = 0;
  for (int ib = 0; ib < nb; ++ib) {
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
    // X5T_LOAD: a saved state (hydro_w of every block) replaces the column
    if (char const* lp = std::getenv("X5T_LOAD")) {
      static std::vector<torch::Tensor> saved;
      if (saved.empty()) torch::load(saved, lp);
      TORCH_CHECK((int)saved.size() == nb, "X5T_LOAD: block count mismatch");
      vars[ib]["hydro_w"] = saved[ib].to(device).to(torch::kDouble);
    }
    ncells += (int64_t)(iu - il + 1) * (nc2 - 2 * c->options->nghost()) *
              (nc3 - 2 * c->options->nghost());
  }
  double t = mesh->initialize(vars);
  auto pintg = b0->pintg;
  int nstage = pintg->stages.size();
  int nsub = b0->options->multirate_substeps();
  std::vector<int> panels(nb, 0);
  for (int ib = 0; ib < nb; ++ib)
    panels[ib] = mesh->blocks[ib]->get_layout()->panel_of(
        mesh->blocks[ib]->options->layout()->rank());
  std::cout << "blocks=" << nb << " cells=" << ncells
            << " integrator=" << pintg->options->type() << " stages=" << nstage
            << " cfl=" << pintg->options->cfl()
            << " multirate_substeps=" << nsub
            << " fast_operator=" << b0->options->multirate_fast_operator()
            << " vertical=" << b0->options->multirate_vertical()
            << " seam_correction=" << b0->options->multirate_seam_correction()
            << " dtype=" << vars[0].at("hydro_u").dtype() << " tlim=" << tlim
            << " nlim=" << nlim << std::endl;

  // totals of the conserved mass and energy over the interior of all panels
  std::vector<torch::Tensor> vol(nb);
  std::vector<std::vector<torch::indexing::TensorIndex>> sls(nb);
  for (int ib = 0; ib < nb; ++ib) {
    auto b = mesh->blocks[ib];
    auto sl = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
    sls[ib] = {sl[0], sl[1], sl[2]};
    vol[ib] = b->pcoord->cell_volume().index(sls[ib]).to(torch::kDouble);
  }
  auto totals = [&](double& mass, double& energy) {
    mass = 0.;
    energy = 0.;
    for (int ib = 0; ib < nb; ++ib) {
      auto u = vars[ib].at("hydro_u").to(torch::kDouble);
      mass += (u[IDN].index(sls[ib]) * vol[ib]).sum().item<double>();
      energy += (u[IPR].index(sls[ib]) * vol[ib]).sum().item<double>();
    }
  };
  double mass0, energy0;
  totals(mass0, energy0);
  std::cout << "TOTALS0 mass=" << std::setprecision(17) << mass0
            << " energy=" << energy0 << std::setprecision(6) << std::endl;

  auto corner_metric = [&](int cycle, int retries) {
    for (int ib = 0; ib < nb; ++ib) {
      auto& b = mesh->blocks[ib];
      auto u1 =
          vars[ib].at("hydro_w")[IVX].index(sls[ib]).abs().narrow(2, 0, 4);
      int n3 = u1.size(0), n2 = u1.size(1);
      auto cm = torch::zeros_like(u1);
      for (int k : {0, n3 - 1})
        for (int j : {0, n2 - 1}) cm[k][j].fill_(1.);
      double corner = (u1 * cm).max().item<double>();
      double interior = (u1 * (1. - cm)).max().item<double>();
      double clamp = -1.;
      auto pc = b->phydro->picorr;
      if (pc && pc->clamp_residual().defined())
        clamp =
            pc->clamp_residual().cpu().to(torch::kDouble).max().item<double>();
      std::cout << "CORNERMET cycle=" << cycle << " t=" << t
                << " panel=" << panels[ib] << " corner_u1=" << corner
                << " interior_u1=" << interior << " clamp=" << clamp
                << " retries=" << retries << std::endl;
    }
  };

  std::vector<double> t_stage(nstage, 0.);
  double t_dt = 0., dt_sum = 0.;
  int retries = 0, cycle = 0, first_redo = -1;
  auto w0 = clk::now();
  while (t < tlim && cycle < nlim) {
    sync();
    auto d0 = clk::now();
    double dt = mesh->max_time_step(vars);
    if (t + dt > tlim) dt = tlim - t;
    sync();
    double tdt = std::chrono::duration<double>(clk::now() - d0).count();
    std::vector<double> ts(nstage, 0.);
    for (int stage = 0; stage < nstage; ++stage) {
      auto s0 = clk::now();
      mesh->forward(vars, dt, stage);
      sync();
      ts[stage] = std::chrono::duration<double>(clk::now() - s0).count();
    }
    int err = mesh->check_redo(vars);
    sync();
    t_dt += tdt;
    for (int s = 0; s < nstage; ++s) t_stage[s] += ts[s];
    if (err > 0) {
      ++retries;
      if (first_redo < 0) first_redo = cycle + 1;
      std::cout << "REDO cycle=" << cycle + 1 << " t=" << t << " dt=" << dt
                << " retries=" << retries << std::endl;
      if (retries > max_retries) {
        std::cout << "ABORT retries>" << max_retries << std::endl;
        break;
      }
      continue;
    }
    if (err < 0) {
      std::cout << "ABORT err<0 at cycle " << cycle + 1 << std::endl;
      break;
    }
    ++cycle;
    mesh->set_cycle(cycle);
    t += dt;
    dt_sum += dt;
    double mass, energy;
    totals(mass, energy);
    double maxu1 = 0., maxvh = 0.;
    for (int ib = 0; ib < nb; ++ib) {
      auto w = vars[ib].at("hydro_w");
      maxu1 = std::max(maxu1, w[IVX].index(sls[ib]).abs().max().item<double>());
      maxvh = std::max(
          maxvh, std::max(w[IVY].index(sls[ib]).abs().max().item<double>(),
                          w[IVZ].index(sls[ib]).abs().max().item<double>()));
    }
    std::cout << "MAXU cycle=" << cycle << " maxu1=" << maxu1
              << " maxvh=" << maxvh << " dt=" << dt
              << " dt_adv1=" << 3000. / std::max(maxu1, 1e-30) << std::endl;
    std::cout << "STEP cycle=" << cycle << " t=" << t << " dt=" << dt
              << " stage_ms=";
    for (int s = 0; s < nstage; ++s) std::cout << (s ? "," : "") << 1e3 * ts[s];
    std::cout << " dt_ms=" << 1e3 * tdt << " dmass=" << std::setprecision(10)
              << mass / mass0 - 1. << " denergy=" << energy / energy0 - 1.
              << std::setprecision(6) << " retries=" << retries << std::endl;
    corner_metric(cycle, retries);
  }
  sync();
  double wall = std::chrono::duration<double>(clk::now() - w0).count();
  double mass, energy;
  totals(mass, energy);
  int attempts = cycle + retries;
  std::cout << "STAGES attempts=" << attempts << " stage_ms=[";
  double stage_sum = 0.;
  for (int s = 0; s < nstage; ++s) {
    std::cout << (s ? "," : "") << 1e3 * t_stage[s] / std::max(1, attempts);
    stage_sum += t_stage[s];
  }
  std::cout << "] step_ms=" << 1e3 * stage_sum / std::max(1, attempts)
            << " dt_ms=" << 1e3 * t_dt / std::max(1, attempts) << std::endl;
  std::cout << "SUMMARY steps=" << cycle << " retries=" << retries
            << " first_redo=" << first_redo << " t_end=" << t
            << " wall_s=" << wall
            << " wall_per_simday=" << wall * 86400. / std::max(t, 1e-30)
            << " mean_dt=" << dt_sum / std::max(1, cycle)
            << " dmass=" << std::setprecision(10) << mass / mass0 - 1.
            << " denergy=" << energy / energy0 - 1. << std::setprecision(6)
            << " substeps_n=" << nsub << std::endl;
  if (char const* sp = std::getenv("X5T_SAVE")) {
    std::vector<torch::Tensor> out;
    for (int ib = 0; ib < nb; ++ib)
      out.push_back(vars[ib].at("hydro_w").cpu().contiguous());
    torch::save(out, sp);
    std::cout << "SAVED hydro_w of " << nb << " blocks to " << sp
              << " at t=" << t << std::endl;
  }
  return 0;
}
