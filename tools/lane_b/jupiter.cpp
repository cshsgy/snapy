#include "mesh_ark.hpp"

#include <snap/eos/ideal_moist.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/layout/process_group.hpp>

#include <kintera/constants.h>
#include <kintera/kinetics/kinetics.hpp>
#include <kintera/kinetics/kinetics_formatter.hpp>
#include <kintera/thermo/relative_humidity.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <torch/torch.h>

namespace {
using namespace snap;
using namespace snap::lane_b;
namespace fs = std::filesystem;

struct Args {
  std::map<std::string, std::string> values;
  explicit Args(int argc, char** argv) {
    TORCH_CHECK((argc - 1) % 2 == 0, "arguments must be --name value pairs");
    for (int i = 1; i < argc; i += 2) values.emplace(argv[i], argv[i+1]);
  }
  std::string get(std::string key, std::string fallback = "") const {
    auto it = values.find(key);
    return it == values.end() ? fallback : it->second;
  }
  double number(std::string key, const char* fallback) const {
    return std::stod(get(key, fallback));
  }
};

int panel_id(MeshBlock const& block) {
  auto layout = block->get_layout();
  return std::get<2>(layout->loc_of(layout->options->rank()));
}

fs::path panel_file(const fs::path& dir, MeshBlock const& b) {
  return dir / ("panel-" + std::to_string(panel_id(b)) + ".pt");
}

// Same adiabatic then isothermal column construction as run_hydro.cpp.
// A reproducible small perturbation is keyed by panel and is saved only once.
torch::Tensor initial(MeshBlock const& b, YAML::Node const& c) {
  auto opt = b->phydro->options->eos()->thermo();
  kintera::ThermoX thermo(opt);
  auto coord = b->pcoord;
  auto options = coord->x1v.options().dtype(torch::kFloat64);
  thermo->to(options.device());
  int n3 = coord->options->nc3(), n2 = coord->options->nc2(), n1 = coord->options->nc1();
  int ny = b->phydro->peos->nvar() - ICY;
  auto problem = c["problem"];
  auto p = torch::full({n3, n2}, problem["Ps"].as<double>(1e5), options);
  auto temp = torch::full_like(p, problem["Ts"].as<double>(300.));
  auto frac = torch::zeros({n3, n2, ny + 1}, options);
  for (int i = 1; i <= ny; ++i)
    frac.select(-1, i).fill_(problem["x" + opt->species()[i]].as<double>(0.));
  frac.select(-1, 0).copy_(1. - frac.slice(-1, 1).sum(-1));
  const double Tmin = problem["Tmin"].as<double>(200.);
  const double gravity = -c["forcing"]["const-gravity"]["grav1"].as<double>();
  auto w = torch::zeros({ICY + ny, n3, n2, n1}, options);
  auto extrapolate = [&](double dz) {
    thermo->extrapolate_dz(temp, p, frac,
                          kintera::ExtrapOptions().dz(dz).grav(gravity).ds_dz(0.));
  };
  extrapolate(.5 * coord->dx1f[coord->il()].item<double>());
  bool isothermal = false;
  for (int i = coord->il(); i <= coord->iu(); ++i) {
    auto conc = thermo->compute("TPX->V", {temp, p, frac});
    w[IPR].select(-1, i).copy_(p);
    w[IDN].select(-1, i).copy_(thermo->compute("V->D", {conc}));
    w.slice(0, ICY).select(-1, i).copy_(thermo->compute("X->Y", {frac}));
    if (i == coord->iu()) break;
    isothermal |= temp.min().item<double>() < Tmin;
    double dz = coord->dx1v[i + 1].item<double>();
    if (isothermal) {
      auto mu = (thermo->mu * frac).sum(-1);
      p *= torch::exp(-gravity * mu * dz / (kintera::constants::Rgas * temp));
    } else {
      extrapolate(dz);
    }
  }
  auto x = torch::arange(w[IVX].numel(), options).view_as(w[IVX]);
  w[IVX].copy_(.005 * (1. + (x * .617 + panel_id(b)).sin()));
  w[IVY].copy_(.005 * (1. + (x * .823 + panel_id(b)).cos()));
  return w;
}

void write_checkpoint(const fs::path& dest, Mesh mesh, MeshVariables const& vars,
                      double t, int cycle) {
  fs::create_directories(dest);
  for (size_t b = 0; b < vars.size(); ++b) {
    auto file = panel_file(dest, mesh->blocks[b]);
    TORCH_CHECK(!fs::exists(file), "checkpoint panel already exists");
    std::vector<torch::Tensor> archive{vars[b].at("hydro_u").cpu(),
                                       torch::tensor({t, double(cycle)}, torch::kFloat64)};
    torch::save(archive, file.string());
  }
}

void initialize(Mesh mesh, MeshVariables& vars, YAML::Node const& config,
                const std::string& checkpoint, double& t, int& cycle) {
  for (size_t b = 0; b < vars.size(); ++b) {
    auto block = mesh->blocks[b];
    if (checkpoint.empty()) {
      vars[b]["hydro_w"] = initial(block, config);
      continue;
    }
    std::vector<torch::Tensor> archive;
    torch::load(archive, panel_file(checkpoint, block).string());
    TORCH_CHECK(archive.size() == 2 && archive[1].numel() == 2, "invalid panel checkpoint");
    auto time = archive[1][0].item<double>();
    auto serial = archive[1][1].item<int>();
    if (b == 0) { t = time; cycle = serial; }
    TORCH_CHECK(t == time && cycle == serial, "panel checkpoint times differ");
    auto u = archive[0].to(block->pcoord->x1v.device());
    auto w = block->phydro->peos->forward(u.clone());
    vars[b]["hydro_w"] = w;
    vars[b]["checkpoint_u"] = u;
  }
  // Store the exact loaded conserved state after native grid/EOS setup.
  std::vector<torch::Tensor> saved(vars.size());
  for (size_t b = 0; b < vars.size(); ++b) {
    if (checkpoint.empty()) continue;
    saved[b] = vars[b].at("checkpoint_u");
    vars[b].erase("checkpoint_u");
  }
  mesh->initialize(vars);
  if (!checkpoint.empty()) {
    for (size_t b = 0; b < vars.size(); ++b) {
      vars[b].at("hydro_u").copy_(saved[b]);
      mesh->blocks[b]->phydro->peos->forward(saved[b].clone(), vars[b].at("hydro_w"));
    }
  }
}

int floor_stage(Mesh mesh) {
  int local = 0;
  for (auto& block : mesh->blocks) {
    auto marks = block->phydro->peos->limiter_marks();
    if (marks.defined()) local |= marks[0].item<int>();
  }
  return local;
}

void json_array(std::ostream& out, const std::vector<double>& data) {
  out << '[';
  for (size_t i = 0; i < data.size(); ++i) out << (i ? "," : "") << data[i];
  out << ']';
}

}  // namespace

int main(int argc, char** argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  torch::NoGradGuard gradients;
  Args args(argc, argv);
  const auto deck = args.get("--deck");
  const auto case_dir = fs::path(args.get("--output"));
  const auto method = args.get("--method", "rk3s4");
  const bool implicit = method == "ark3";
  TORCH_CHECK(!deck.empty() && !case_dir.empty() && (method == "rk3s4" || implicit),
              "specify --deck, --output and --method rk3s4|ark3");
  TORCH_CHECK(args.get("--execution", "eager") == "eager", "only eager is supported");
  const bool cuda = args.get("--device", "cuda") == "cuda";
  TORCH_CHECK(!cuda || torch::cuda::is_available(), "CUDA requested but unavailable");
  auto opts = MeshOptionsImpl::from_yaml(deck);
  opts->blocks_per_process(args.number("--blocks-per-process", "1"));
  opts->block()->intg()->type("rk3s4");
  opts->block()->intg()->cfl(args.number("--cfl", "1.4"));
  opts->block()->intg()->tlim(-1.);
  opts->block()->intg()->nlim(-1);
  opts->block()->execution("eager");
  opts->block()->outputs().clear();  // identical I/O policy, snapshots outside timing
  auto lay = opts->block()->layout();
  lay->device(cuda ? "cuda" : "cpu");
  if (cuda) lay->device_id(lay->local_rank());
  auto device = cuda ? torch::Device(torch::kCUDA, lay->local_rank()) : torch::Device(torch::kCPU);
  auto mesh = Mesh(opts);
  mesh->to(device, torch::kFloat64);
  auto config = YAML::LoadFile(deck);
  MeshVariables vars(mesh->blocks.size());
  double t = 0.;
  int cycle = 0;
  initialize(mesh, vars, config, args.get("--checkpoint"), t, cycle);
  mesh->set_cycle(cycle);
  if (config["reactions"])
    mesh->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(deck));
  MeshArk ark(mesh);
  const auto mesh_memory = device_memory(device);
  const auto proc_rank = lay->process_rank();
  auto max_global = [&](int value) { return ark.global(torch::tensor(value), true).item<int>(); };
  const double initial_time = t;
  const auto horizon = t + args.number("--seconds", "86400");
  const int step_limit = args.number("--steps", "0");
  const bool initialise_only = args.get("--initialize-only", "false") == "true";
  const double target = args.number("--acoustic-c", "4");
  const double output_interval = args.number("--virtual-output-interval", "1e4");
  const int warmup = args.number("--warmup-steps", "2");
  const bool profile = args.get("--profile", "false") == "true";
  Timing timing;
  timing.split_exchange = profile;
  ArkOptions solve;
  solve.rtol = args.number("--true-rtol", "1e-8");
  const auto phase_start = Timing::Clock::now();
  double step_seconds_total = 0.;
  double timed_simulated = 0.;
  int accepted = 0, timed_steps = 0, redo = 0, floors = 0;
  std::vector<double> achieved, ks[4], residuals[4];
  std::map<std::string, int> causes;
  bool stable = true;
  while (!initialise_only && t < horizon && (!step_limit || accepted < step_limit)) {
    timing.active = accepted >= warmup || profile;
    const auto start = Timing::Clock::now();
    auto rates = ark.rates(vars);
    const auto output = output_interval > 0. ? (std::floor(t / output_interval) + 1.) * output_interval
                                             : horizon;
    double dt = implicit ? std::min(target / rates.sound,
                         rates.wind > 0. ? 1.86 / rates.wind : std::numeric_limits<double>::infinity())
                         : mesh->max_time_step(vars);
    dt = std::min({dt, horizon - t, output - t});
    if (!(dt > 0.) || !std::isfinite(dt)) { stable = false; break; }
    ArkStep result;
    if (!implicit) {
      for (int s = 0; s < 4; ++s) mesh->forward(vars, dt, s);
      floors += max_global(floor_stage(mesh));
      int flag = mesh->check_redo(vars);
      if (flag != 0 || !ark.admissible(vars) || floors) {
        redo += flag != 0;
        stable = false;
        break;
      }
    } else {
      for (int trial = 0;; ++trial) {
        result = ark.attempt(vars, t, dt, timing, solve);
        floors += max_global(floor_stage(mesh));
        if (!result.retry_cause) break;
        ++causes[result.retry_cause];
        ++redo;
        dt *= .5;
        if (trial == 7) { stable = false; break; }
      }
      if (!stable) break;
      if (timing.active)
        for (int s = 0; s < 4; ++s) {
          ks[s].push_back(result.iterations[s]);
          residuals[s].push_back(result.relative_residual[s]);
        }
    }
    ++accepted;
    mesh->set_cycle(++cycle);
    t += dt;
    if (timing.active) {
      device_wait(device);
      step_seconds_total += Timing::elapsed(start);
      timed_simulated += dt;
      ++timed_steps;
      achieved.push_back(dt * rates.sound);
    }
  }
  const auto end_memory = device_memory(device);

  if (stable && !args.get("--write-checkpoint").empty())
    write_checkpoint(args.get("--write-checkpoint"), mesh, vars, t, cycle);
  fs::create_directories(case_dir);
  std::ofstream out(case_dir / ("rank-" + std::to_string(proc_rank) + ".json"));
  TORCH_CHECK(out.good(), "could not open rank report");
  out << std::setprecision(17) << std::boolalpha
      << "{\"rank\":" << proc_rank << ",\"execution\":\"eager\",\"stable\":" << stable
      << ",\"rank_count\":" << lay->process_world_size()
      << ",\"accepted_steps\":" << timed_steps << ",\"steps_including_warmup\":" << accepted
      << ",\"simulated_seconds\":" << timed_simulated << ",\"end_time\":" << t
      << ",\"simulated_seconds_including_warmup\":" << t - initial_time
      << ",\"run_seconds\":" << Timing::elapsed(phase_start)
      << ",\"step_seconds\":" << (timed_steps ? step_seconds_total/timed_steps : 0.)
      << ",\"redo\":" << redo << ",\"interior_floor_clips\":" << floors
      << ",\"mesh_allocated_bytes\":" << mesh_memory.allocated
      << ",\"coefficient_bytes\":" << timing.coefficient_bytes
      << ",\"basis_capacity_bytes\":" << timing.basis_capacity_bytes
      << ",\"setup_peak_through_last_attempt_bytes\":" << timing.setup_peak_allocated_bytes
      << ",\"allocated_bytes\":" << end_memory.allocated
      << ",\"peak_allocated_bytes\":" << end_memory.peak_allocated
      << ",\"reserved_bytes\":" << end_memory.reserved
      << ",\"peak_reserved_bytes\":" << end_memory.peak_reserved << ",\"achieved_c\":";
  json_array(out, achieved);
  out << ",\"stages_k\":[";
  for (int s = 0; s < 4; ++s) { if (s) out << ','; json_array(out, ks[s]); }
  out << "],\"stage_residuals\":[";
  for (int s = 0; s < 4; ++s) { if (s) out << ','; json_array(out, residuals[s]); }
  out << "],\"retry_causes\":{";
  const char* comma = "";
  for (auto const& [cause, count] : causes) {
    out << comma << '"' << cause << "\":" << count; comma = ",";
  }
  out << "},\"phases\":{";
  comma = "";
  for (auto const& [name, stats] : timing.samples) {
    out << comma << '"' << name << "\":{\"seconds\":" << stats.seconds
        << ",\"count\":" << stats.count << '}'; comma = ",";
  }
  out << "}}\n";
  if (proc_rank == 0)
    std::cout << "Jupiter eager " << method << " accepted=" << accepted << " redo=" << redo
              << " floor_marked_attempts=" << floors << " stable=" << stable
              << " final_time=" << t << '\n';
}
