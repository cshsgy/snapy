// X5 f probe (sound-wave Stage 2, Xi 1797804743 point 2): the cost of one
// fb/B substep against one rk3s4 stage on the six-panel moist Jupiter deck in
// one process, host-timed with a device sync around each item.
// Usage: x5f_probe.release -i deck.yaml ; env X5F_STEPS (timed steps, default
// 10, after 2 warm-up steps), X5F_SUBSTEPS (direct substep probes, default 50).
#include <kintera/constants.h>
#include <snap/snap.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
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
  int nsteps = std::getenv("X5F_STEPS") ? std::atoi(std::getenv("X5F_STEPS")) : 10;
  int nprobe = std::getenv("X5F_SUBSTEPS") ? std::atoi(std::getenv("X5F_SUBSTEPS")) : 50;

  auto opts = MeshOptionsImpl::from_yaml(infile);
  torch::Device device(torch::kCPU);
  if (torch::cuda::is_available() && opts->block()->layout()->device() == "cuda") {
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
  thermo_x->extrapolate_dz(temp, pres, xfrac,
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
    thermo_x->extrapolate_dz(temp, pres, xfrac,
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
    ncells += (int64_t)(iu - il + 1) * (nc2 - 2 * c->options->nghost()) *
              (nc3 - 2 * c->options->nghost());
  }
  double t = mesh->initialize(vars);
  auto pintg = b0->pintg;
  int nstage = pintg->stages.size();
  int nsub = b0->options->multirate_substeps();
  std::cout << "blocks=" << nb << " cells=" << ncells << " integrator=" << pintg->options->type()
            << " stages=" << nstage << " cfl=" << pintg->options->cfl()
            << " multirate_substeps=" << nsub
            << " fast_operator=" << b0->options->multirate_fast_operator()
            << " vertical=" << b0->options->multirate_vertical() << std::endl;

  // (1) steps: per-stage time, 2 warm-up steps excluded
  std::vector<double> t_stage(nstage, 0.);
  double t_dt = 0.;
  int timed = 0, retries = 0, cycle = 0;
  double dt_last = 0.;
  for (int step = 0; step < nsteps + 2; ++step) {
    sync();
    auto d0 = clk::now();
    double dt = mesh->max_time_step(vars);
    sync();
    double tdt = std::chrono::duration<double>(clk::now() - d0).count();
    dt_last = dt;
    std::vector<double> ts(nstage, 0.);
    for (int stage = 0; stage < nstage; ++stage) {
      auto s0 = clk::now();
      mesh->forward(vars, dt, stage);
      sync();
      ts[stage] = std::chrono::duration<double>(clk::now() - s0).count();
    }
    int err = mesh->check_redo(vars);
    sync();
    if (err > 0) {
      ++retries;
      std::cout << "redo at step " << step << std::endl;
      continue;
    }
    if (err < 0) break;
    ++cycle;
    mesh->set_cycle(cycle);
    t += dt;
    if (step >= 2) {
      ++timed;
      t_dt += tdt;
      for (int s = 0; s < nstage; ++s) t_stage[s] += ts[s];
    }
    std::cout << "step " << step << " dt=" << dt << " stage_ms=";
    for (int s = 0; s < nstage; ++s) std::cout << (s ? "," : "") << 1e3 * ts[s];
    std::cout << " dt_ms=" << 1e3 * tdt << std::endl;
  }
  double stage_sum = 0.;
  std::cout << "STAGES timed=" << timed << " retries=" << retries << " dt=" << dt_last
            << " stage_ms=[";
  for (int s = 0; s < nstage; ++s) {
    std::cout << (s ? "," : "") << 1e3 * t_stage[s] / std::max(1, timed);
    stage_sum += t_stage[s];
  }
  std::cout << "] step_ms=" << 1e3 * stage_sum / std::max(1, timed)
            << " dt_ms=" << 1e3 * t_dt / std::max(1, timed) << std::endl;

  // (2) the direct substep probe: freeze the coefficients from the current
  // state, then K times one substep on a zero perturbation and its exchange
  if (nsub >= 0 && nprobe > 0) {
    mesh->multirate_begin(vars);
    std::vector<torch::Tensor> es(nb);
    for (int ib = 0; ib < nb; ++ib)
      es[ib] = torch::zeros_like(vars[ib].at("hydro_u")).to(torch::kDouble);
    double tau = dt_last / std::max(1, nsub);
    // warm-up
    for (int k = 0; k < 3; ++k) {
      mesh->multirate_substep(es, tau);
      mesh->multirate_exchange(es);
    }
    sync();
    double t_sub = 0., t_exch = 0.;
    for (int k = 0; k < nprobe; ++k) {
      auto a0 = clk::now();
      mesh->multirate_substep(es, tau);
      sync();
      t_sub += std::chrono::duration<double>(clk::now() - a0).count();
      auto e0 = clk::now();
      mesh->multirate_exchange(es);
      sync();
      t_exch += std::chrono::duration<double>(clk::now() - e0).count();
    }
    double stage_ms = 1e3 * stage_sum / std::max(1, timed) / nstage;
    double sub_ms = 1e3 * t_sub / nprobe, exch_ms = 1e3 * t_exch / nprobe;
    std::cout << "SUBSTEP probes=" << nprobe << " tau=" << tau << " substep_ms=" << sub_ms
              << " exchange_ms=" << exch_ms << " total_ms=" << sub_ms + exch_ms
              << " stage_ms_mean=" << stage_ms
              << " f=" << (sub_ms + exch_ms) / stage_ms
              << " f_arith=" << sub_ms / stage_ms << " f_exch=" << exch_ms / stage_ms
              << std::endl;
  }
  return 0;
}
