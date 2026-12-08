// yaml
#include <yaml-cpp/yaml.h>

#include <algorithm>

// kintera
#include <kintera/constants.h>

#include <kintera/kinetics/kinetics.hpp>
#include <kintera/kinetics/kinetics_formatter.hpp>
#include <kintera/thermo/relative_humidity.hpp>

// snap
#include <snap/chemistry/chemistry_source.hpp>
#include <snap/mesh/meshblock.hpp>

#include <cmath>
#include <cstdlib>

#include "command_line.hpp"

using namespace snap;

int main(int argc, char **argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);

  // read parameters
  auto cli = CommandLine::ParseArguments(argc, argv);
  if (!cli) return 0;

  // input file
  auto infile = std::string(cli->input_filename);

  auto config = YAML::LoadFile(infile);
  auto Ps = config["problem"]["Ps"].as<double>(1.e5);
  auto Ts = config["problem"]["Ts"].as<double>(300.);
  auto Tmin = config["problem"]["Tmin"].as<double>(200.);
  auto grav = -config["forcing"]["const-gravity"]["grav1"].as<double>();
  auto fixed_dt = config["problem"]["dt"].as<double>(1.e30);

  // initialize the block
  auto op_block = MeshBlockOptionsImpl::from_yaml(infile);
  auto block = MeshBlock(op_block);

  torch::Device device(torch::kCPU);
  if (torch::cuda::is_available() && op_block->layout()->device() == "cuda") {
    std::cout << "Running on CUDA" << std::endl;
    int device_id = op_block->layout()->device_id();
    if (device_id < 0) device_id = op_block->layout()->local_rank();
    device = torch::Device(torch::kCUDA, device_id);
  }

  block->to(device);

  // [m6b] the chemistry step is REGISTERED on the block (set_chemistry), so the
  // library runs it in the chemistry slot, the last op of the last RK stage
  // (MeshBlockImpl::stage_chemistry). With sedimentation/subcycle it runs
  // n x (apply_sedimentation(u, dt/n); chemistry(dt/n)) there, n from
  // chemistry/dt_max. The driver calls neither apply_sedimentation nor
  // ChemistrySource::forward itself.
  block->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(infile));
  TORCH_CHECK(block->chemistry() != nullptr, "[m6b] set_chemistry did not register");
  TORCH_CHECK(!(block->phydro->psed && block->phydro->psed->options->split()) ||
                  block->sed_subcycle(),
              "[m6b] sedimentation/split: true needs sedimentation/subcycle: true "
              "(this driver does not call apply_sedimentation)");

  // useful modules
  auto phydro = block->phydro;
  auto pcoord = block->pcoord;
  auto peos = phydro->peos;
  auto m = block->named_modules()["hydro.eos.thermo"];
  auto thermo_y = std::dynamic_pointer_cast<kintera::ThermoYImpl>(m);

  // dimensions and indices
  int nc3 = pcoord->x3v.size(0);
  int nc2 = pcoord->x2v.size(0);
  int nc1 = pcoord->x1v.size(0);
  int ny = thermo_y->options->species().size() - 1;
  int nvar = peos->nvar();

  // construct an adiabatic atmosphere
  kintera::ThermoX thermo_x(thermo_y->options);
  thermo_x->to(device);

  auto temp =
      Ts *
      torch::ones({nc3, nc2},
                  torch::TensorOptions().dtype(torch::kDouble).device(device));

  auto pres =
      Ps *
      torch::ones({nc3, nc2},
                  torch::TensorOptions().dtype(torch::kDouble).device(device));

  auto xfrac =
      torch::zeros({nc3, nc2, 1 + ny},
                   torch::TensorOptions().dtype(torch::kDouble).device(device));

  // seeded initial noise (problem/seed); without the key the generator is
  // left as it is
  if (config["problem"]["seed"])
    torch::manual_seed(config["problem"]["seed"].as<uint64_t>());
  auto w = torch::zeros(
      {nvar, nc3, nc2, nc1},
      torch::TensorOptions().dtype(torch::kFloat64).device(device));

  // read in compositions
  for (int i = 1; i <= ny; ++i) {
    auto name = thermo_y->options->species()[i];
    auto xmixr = config["problem"]["x" + name].as<double>(0.);
    xfrac.select(2, i) = xmixr;
  }

  // dry air mole fraction
  xfrac.select(2, 0) = 1. - xfrac.narrow(-1, 1, ny).sum(-1);

  // adiabatic extrapolate half a grid to cell center
  int il = pcoord->il();
  int iu = pcoord->iu();
  auto dz = pcoord->dx1f[il].item<double>();
  thermo_x->extrapolate_dz(
      temp, pres, xfrac,
      kintera::ExtrapOptions().dz(dz / 2.).grav(grav).ds_dz(0.));

  int i = il;
  int nvapor = thermo_x->options->vapor_ids().size();
  int ncloud = thermo_x->options->cloud_ids().size();
  for (; i <= iu; ++i) {
    auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});

    w[IPR].select(2, i) = pres;
    w[IDN].select(2, i) = thermo_x->compute("V->D", {conc});

    auto result = thermo_x->compute("X->Y", {xfrac});
    w.narrow(0, ICY, ny).select(3, i) = thermo_x->compute("X->Y", {xfrac});

    if ((temp < Tmin).any().item<double>()) break;
    // step centre i -> i+1 by the centre spacing, not the cell width
    dz = pcoord->dx1v[i + 1].item<double>();
    thermo_x->extrapolate_dz(
        temp, pres, xfrac,
        kintera::ExtrapOptions().dz(dz).grav(grav).ds_dz(0.));
  }

  // isothermal extrapolation
  for (; i <= iu; ++i) {
    auto mu = (thermo_x->mu * xfrac).sum(-1);
    dz = pcoord->dx1v[i].item<double>();  // centre i-1 -> i
    pres *= exp(-grav * mu * dz / (kintera::constants::Rgas * temp));
    auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});
    w[IPR].select(2, i) = pres;
    w[IDN].select(2, i) = thermo_x->compute("V->D", {conc});
    w.narrow(0, ICY, ny).select(3, i) = thermo_x->compute("X->Y", {xfrac});
  }

  // add noise
  w[IVX] += 0.01 * torch::rand_like(w[IVX]);
  w[IVY] += 0.01 * torch::rand_like(w[IVY]);

  // initialize
  std::map<std::string, torch::Tensor> vars;
  vars["hydro_w"] = w;
  double current_time = block->initialize(vars, cli->restart_filename);

  // user output variables
  // (1) total precipitable mass fraction [kg/kg]
  block->user_output_callback = [&](Variables const &vars) {
    auto w = vars.at("hydro_w");
    Variables out;
    out["qtol"] = w.narrow(0, ICY, ny).sum(0);
    return out;
  };

  // [m6b] the library substeps (chemistry slot): report what it will do
  {
    int n = block->chemistry_substeps(fixed_dt);
    std::cout << "m6b: chemistry registered; sedimentation/subcycle "
              << (block->sed_subcycle() ? "on" : "off") << "; " << n
              << " substep(s) of " << fixed_dt / n << " s per dynamics step of "
              << fixed_dt << " s, inside the last RK stage" << std::endl;
  }

  // the surface rain sink: the precipitating species (problem/rain_species)
  double surface_rain = 0.;
  int rain_index = -1;
  {
    auto rname = config["problem"]["rain_species"].as<std::string>("H2O(l,p)");
    auto const& names = thermo_y->options->species();
    for (int n = 1; n < (int)names.size(); ++n)
      if (names[n] == rname) rain_index = n - 1;
    TORCH_CHECK(rain_index >= 0, "rain species ", rname, " not found");
  }
  block->user_output_callback = [&](Variables const &vars) {
    auto w = vars.at("hydro_w");
    Variables out;
    out["qtol"] = w.narrow(0, ICY, ny).sum(0);
    out["surface_rain"] = torch::full_like(w[IDN], surface_rain);
    return out;
  };

  // time loop
  if (cli->restart_filename == nullptr) {
    block->make_outputs(vars, current_time);
  }

  while (!block->pintg->stop(block->cycle, current_time)) {
    // CRM gate driver (workspace only): a fixed dt from problem/dt sets the
    // horizontal acoustic Courant number; max_time_step (advective limits
    // with implicit-directions) only caps it
    // CRM rerun (workspace only): pure fixed dt, no max_time_step cap
    auto dt = fixed_dt;
    block->print_cycle_info(vars, current_time, dt);

    // evolve dynamics
    for (int stage = 0; stage < block->pintg->stages.size(); ++stage) {
      block->forward(vars, dt, stage);
    }

    // [m6b diag] the stepped state before the redo gate: U rows and W = U->W
    if (std::getenv("M6B_DIAG")) {
      auto interior = block->part({0, 0, 0}, PartOptions().exterior(false));
      auto u = vars.at("hydro_u").index(interior);
      auto wd = peos->compute("U->W", {vars.at("hydro_u").clone()}).index(interior);
      for (int row = 0; row < u.size(0); ++row)
        std::cout << "  pre-check U row " << row << " min=" << u[row].min().item<double>()
                  << " max=" << u[row].max().item<double>() << " nan=" << u[row].isnan().sum().item<long>()
                  << " | W min=" << wd[row].min().item<double>() << " max=" << wd[row].max().item<double>()
                  << " nan=" << wd[row].isnan().sum().item<long>() << std::endl;
      // what the limiter changes: forward (limiter on) vs the plain U->W
      {
        auto uc = vars.at("hydro_u").clone();
        auto wl = torch::empty_like(vars.at("hydro_w"));
        peos->forward(uc, wl);
        auto dw = (wl.index(interior) - wd).abs();
        auto du = (uc.index(interior) - u).abs();
        for (int row = 0; row < dw.size(0); ++row) {
          long nw = (dw[row] > 0.).sum().item<long>(), nu = (du[row] > 0.).sum().item<long>();
          if (nw == 0 && nu == 0) continue;
          auto flat = dw[row].reshape({-1}); auto idx = flat.argmax().item<long>(); auto sz = dw[row].sizes();
          long nj = sz[1], ni = sz[2]; long k = idx / (nj * ni), j = (idx / ni) % nj, i = idx % ni;
          std::cout << "  limiter changed row " << row << ": W cells " << nw << " U cells " << nu
                    << " max dW " << flat[idx].item<double>() << " at k=" << k << " j=" << j << " i=" << i
                    << " W plain=" << wd[row].reshape({-1})[idx].item<double>() << " W lim=" << wl.index(interior)[row].reshape({-1})[idx].item<double>()
                    << " rho=" << wd[IDN].reshape({-1})[idx].item<double>() << " p=" << wd[IPR].reshape({-1})[idx].item<double>() << std::endl;
        }
      }
      auto pr = wd[IPR]; auto flat = pr.reshape({-1});
      auto idx = flat.argmin().item<long>(); auto sz = pr.sizes();
      long nj = sz[1], ni = sz[2]; long k = idx / (nj * ni), j = (idx / ni) % nj, i = idx % ni;
      std::cout << "  pre-check argmin p: k=" << k << " j=" << j << " i=" << i << " p=" << flat[idx].item<double>()
                << " rho=" << wd[IDN].reshape({-1})[idx].item<double>() << std::endl;
    }
    int err = block->check_redo(vars);
    if (err != 0) {  // no redo shrink at a fixed dt: a failed step stops the run
      std::cout << "FIXED-DT STEP FAILED at cycle " << block->cycle << " time "
                << current_time << " (check_redo " << err << ")" << std::endl;
      // [m6b diag] what the floor test saw: interior rows of W and U
      {
        auto interior = block->part({0, 0, 0}, PartOptions().exterior(false));
        for (auto const& key : {std::string("hydro_w"), std::string("hydro_u")}) {
          auto t = vars.at(key).index(interior);
          for (int row = 0; row < t.size(0); ++row) {
            auto r = t[row];
            std::cout << "  diag " << key << " row " << row << " min=" << r.min().item<double>()
                      << " max=" << r.max().item<double>() << " nan=" << r.isnan().sum().item<long>()
                      << std::endl;
          }
        }
      }
      block->finalize(vars, current_time);
      CommandLine::Destroy();
      return 3;
    }

    // [m6b] settling and microphysics already ran inside the last RK stage
    // (registered chemistry slot, sedimentation/subcycle); nothing here

    // surface rain sink: all precipitating water in the lowest layer leaves the
    // domain; density drops by its mass, the other mass fractions renormalise,
    // p, T and v are kept, and the conserved state is rebuilt by the EOS
    {
      int ip = ICY + rain_index;
      auto u = vars.at("hydro_u");
      auto wsink = peos->compute("U->W", {u.clone()});
      auto bottom = [&](torch::Tensor t) { return t.narrow(-1, il, 1); };
      auto yp = bottom(wsink[ip]).clone();
      auto vol = bottom(pcoord->cell_volume().unsqueeze(0))[0];
      auto rho = bottom(wsink[IDN]).clone();
      auto interior2 = [&](torch::Tensor t) {
        return t.narrow(-2, pcoord->jl(), pcoord->ju() - pcoord->jl() + 1)
            .narrow(-3, pcoord->kl(), pcoord->ku() - pcoord->kl() + 1);
      };
      surface_rain += interior2(rho * yp * vol).sum().item<double>();
      bottom(wsink[IDN]).mul_(1. - yp);
      for (int n = 0; n < ny; ++n)
        if (ICY + n != ip) bottom(wsink[ICY + n]).div_(1. - yp);
      bottom(wsink[ip]).zero_();
      auto unew = peos->compute("W->U", {wsink});
      bottom(u).copy_(bottom(unew));
      if (vars.count("hydro_w")) bottom(vars.at("hydro_w")).copy_(bottom(wsink));
    }

    // make outputs
    ++block->cycle;
    current_time += dt;
    block->make_outputs(vars, current_time);
  }

  int status = block->finalize(vars, current_time);

  CommandLine::Destroy();
  return status;
}
