#include "mesh_ark.hpp"
#include "substep.hpp"
#include "column.hpp"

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

torch::Tensor input_direction(const torch::Tensor& w, int phase) {
  auto seed = torch::arange(w[IPR].numel(), w.options()).view_as(w[IPR]);
  auto p = torch::zeros_like(w);
  p[IPR].copy_(w[IPR] * (seed * .731 + phase).sin() * 1e-5);
  for (int row : {IVX, IVY, IVZ}) {
    p[row].copy_((seed * (.219 + .112 * row) + phase).cos() * .01);
  }
  return p;
}

torch::Tensor inside(torch::Tensor t, const CoordinateImpl& c) {
  return t.slice(-3, c.kl(), c.ku() + 1).slice(-2, c.jl(), c.ju() + 1)
      .slice(-1, c.il(), c.iu() + 1);
}

// Keep the native radial advection, shear and source bounds. ARK supplies
// its own horizontal acoustic and advection limits on the cubed sphere.
double native_remaining_dt(Mesh mesh, const MeshVariables& vars) {
  double local = std::numeric_limits<double>::infinity();
  for (size_t b = 0; b < vars.size(); ++b) {
    auto& block = mesh->blocks[b];
    auto vic = block->phydro->options->icorr();
    TORCH_CHECK(vic && vic->directions() == std::vector<int>{1},
                "the Jupiter timing cap requires native x1-only VIC");
    local = std::min(local, block->phydro->max_time_step(
        vars[b].at("hydro_w"), /*include_horizontal_transport=*/false));
  }
  return mesh->blocks.front()->global_time_step(local);
}

// Per-row comparison of one action against its CPU reference. Each row's
// absolute error is divided by a reference scale. With shared_momentum the
// three momentum rows (IVX..IVZ) share one scale, the max |CPU| over those
// rows: the horizontal action's radial row carries only the lateral metric
// term and is about 1e-6 of its horizontal momentum rows, so round-off at the
// momentum scale divided by the radial row's own maximum reads 1e-11 (step 0
// on six GH200 nodes, 2026-12-07). Every other row keeps its own scale. The
// report keeps every row's absolute error and own-scale relative error.
struct RowReport {
  std::vector<double> absolute, own_scale, gate;
  double momentum_scale = 0.;
  double gate_max = 0.;
};

std::vector<double> to_vector(const torch::Tensor& t) {
  auto c = t.contiguous();
  return std::vector<double>(c.data_ptr<double>(), c.data_ptr<double>() + c.numel());
}

RowReport compare_rows(torch::Tensor actual, torch::Tensor expected, bool shared_momentum) {
  actual = actual.cpu().flatten(1);
  expected = expected.cpu().flatten(1);
  TORCH_CHECK(actual.isfinite().all().item<bool>() && expected.isfinite().all().item<bool>(),
              "nonfinite validation action");
  auto scale = expected.abs().amax(1);
  auto error = (actual - expected).abs().amax(1);
  TORCH_CHECK(torch::logical_or(scale.ne(0), error.eq(0)).all().item<bool>(),
              "nonzero action in a zero CPU reference row");
  auto own_scale = torch::where(scale.eq(0), 1., scale);
  auto gate_scale = own_scale.clone();
  RowReport report;
  if (shared_momentum) {
    TORCH_CHECK(scale.numel() > IVZ, "momentum rows missing from the action");
    report.momentum_scale = scale.slice(0, IVX, IVZ + 1).amax().item<double>();
    gate_scale.slice(0, IVX, IVZ + 1).fill_(report.momentum_scale > 0. ? report.momentum_scale : 1.);
  }
  auto gate = error / gate_scale;
  report.absolute = to_vector(error);
  report.own_scale = to_vector(error / own_scale);
  report.gate = to_vector(gate);
  report.gate_max = gate.amax().item<double>();
  return report;
}

void merge_rows(RowReport& into, const RowReport& report) {
  if (into.absolute.empty()) {
    into = report;
    return;
  }
  TORCH_CHECK(into.absolute.size() == report.absolute.size(), "row count differs between blocks");
  for (size_t r = 0; r < report.absolute.size(); ++r) {
    into.absolute[r] = std::max(into.absolute[r], report.absolute[r]);
    into.own_scale[r] = std::max(into.own_scale[r], report.own_scale[r]);
    into.gate[r] = std::max(into.gate[r], report.gate[r]);
  }
  into.momentum_scale = std::max(into.momentum_scale, report.momentum_scale);
  into.gate_max = std::max(into.gate_max, report.gate_max);
}

void json_rows(std::ostream& out, const RowReport& report) {
  out << '[';
  for (size_t r = 0; r < report.absolute.size(); ++r) {
    out << (r ? "," : "") << "{\"row\":" << r << ",\"absolute_max\":" << report.absolute[r]
        << ",\"own_scale_relative\":" << report.own_scale[r]
        << ",\"gate_relative\":" << report.gate[r] << '}';
  }
  out << ']';
}

void print_rows(const std::string& label, int rank, const RowReport& report) {
  for (size_t r = 0; r < report.absolute.size(); ++r) {
    std::cout << "step 0 " << label << " rank=" << rank << " row=" << r
              << " absolute=" << report.absolute[r] << " own_scale=" << report.own_scale[r]
              << " gate=" << report.gate[r] << std::endl;
  }
}

void validate_action(Mesh test, Mesh cpu, const YAML::Node& config,
                     const fs::path& output, int rank, const std::string& result_role) {
  MeshVariables cpu_vars(cpu->blocks.size()), test_vars(test->blocks.size());
  for (size_t b = 0; b < cpu_vars.size(); ++b) {
    auto base = initial(cpu->blocks[b], config);
    cpu_vars[b]["hydro_w"] = base;
    test_vars[b]["hydro_w"] = base.to(test->blocks[b]->pcoord->x1v.device(),
                                     /*non_blocking=*/false, /*copy=*/true);
  }
  cpu->initialize(cpu_vars);
  test->initialize(test_vars);
  std::vector<torch::Tensor> wc, wg, dc, dg, dc2, dg2;
  for (size_t b = 0; b < cpu_vars.size(); ++b) {
    wc.push_back(cpu_vars[b].at("hydro_w"));
    wg.push_back(wc.back().to(test_vars[b].at("hydro_w").device(),
                              /*non_blocking=*/false, /*copy=*/true));
    const auto d = input_direction(wc.back(), 0);
    const auto e = input_direction(wc.back(), 1);
    dc.push_back(d);
    dg.push_back(d.to(wg.back().device()));
    dc2.push_back(e);
    dg2.push_back(e.to(wg.back().device()));
  }
  FrozenSphere reference(cpu, wc), candidate(test, wg);
  auto horizontal_cpu = reference.apply(dc);
  auto horizontal_test = candidate.apply(dg);
  double linear = 0., mass_wall = 0.;
  RowReport horizontal, vertical;
  for (size_t b = 0; b < wc.size(); ++b) {
    auto& coord = *cpu->blocks[b]->pcoord;
    auto rows = compare_rows(inside(horizontal_test[b], coord), inside(horizontal_cpu[b], coord),
                             /*shared_momentum=*/true);
    std::cout << "step 0 horizontal rank=" << rank << " block=" << b << " gate_max=" << rows.gate_max
              << " momentum_scale=" << rows.momentum_scale << std::endl;
    merge_rows(horizontal, rows);
    FrozenColumn col_cpu(cpu->blocks[b], wc[b]), col_test(test->blocks[b], wg[b]);
    auto a = col_cpu.apply(dc[b]);
    auto d = col_cpu.apply(dc2[b]);
    rows = compare_rows(col_test.apply(dg[b]), a, /*shared_momentum=*/false);
    std::cout << "step 0 vertical rank=" << rank << " block=" << b << " gate_max=" << rows.gate_max
              << std::endl;
    merge_rows(vertical, rows);
    linear = std::max(linear, compare_rows(col_test.apply(dg[b] + dg2[b]), a + d,
                                           /*shared_momentum=*/false).gate_max);
    auto mass = a[IDN] + a.slice(0, ICY).sum(0);
    auto weighted = mass * inside(coord.cell_volume(), coord);
    auto balance = weighted.sum(-1).abs() / weighted.abs().sum(-1).clamp_min(1e-30);
    mass_wall = std::max(mass_wall, balance.max().item<double>());
  }
  const double h = horizontal.gate_max, v = vertical.gate_max;
  constexpr double action_tolerance = 1e-13;
  const bool passed = h <= action_tolerance && v <= action_tolerance &&
                      linear <= 5e-10 && mass_wall <= 1e-13;
  print_rows("horizontal", rank, horizontal);
  print_rows("vertical", rank, vertical);
  fs::create_directories(output);
  std::ofstream f(output / ("rank-" + std::to_string(rank) + ".json"));
  f << std::boolalpha << std::setprecision(17)
    << "{\"job_step\":0,\"rank\":" << rank << ",\"device\":\"" << wg.front().device().str()
    << "\",\"result_role\":\"" << result_role
    << "\",\"action_relative_tolerance\":" << action_tolerance
    << ",\"horizontal_relative_max\":" << h << ",\"vertical_relative_max\":" << v
    << ",\"vertical_linearity_relative_max\":" << linear
    << ",\"wall_mass_relative_max\":" << mass_wall
    << ",\"horizontal_momentum_scale\":" << horizontal.momentum_scale
    << ",\"horizontal_rows\":";
  json_rows(f, horizontal);
  f << ",\"vertical_rows\":";
  json_rows(f, vertical);
  f << ",\"passed\":" << passed << "}\n";
  f.close();  // a failing rank still leaves its report on disk
  std::cout << "step 0 action validation rank=" << rank << " horizontal=" << h
            << " threshold=" << action_tolerance << " vertical=" << v
            << " linearity=" << linear << " wall_mass=" << mass_wall << std::endl;
  TORCH_CHECK(passed, "action parity, linearity or mass check failed");
}

void vertical_probe(Mesh mesh, const MeshVariables& vars, const Args& args,
                    const fs::path& output, int rank, double time) {
  const int samples = args.number("--vertical-samples", "30");
  const int builds = args.number("--vertical-builds", "3");
  TORCH_CHECK(samples > 0 && builds > 0, "empty vertical timing window");
  const auto device = vars.front().at("hydro_w").device();
  std::vector<std::unique_ptr<FrozenColumn>> columns(vars.size());
  std::vector<torch::Tensor> inputs, outputs(vars.size());
  for (const auto& block : vars) inputs.push_back(input_direction(block.at("hydro_w"), 0));
  Timing timing;
  timing.active = true;
  auto build = [&] {
    // Drop the last cache before measuring another attempt's setup.
    for (auto& column : columns) column.reset();
    mesh->run_block_jobs([&](size_t b) {
      columns[b] = std::make_unique<FrozenColumn>(mesh->blocks[b], vars[b].at("hydro_w"));
    });
  };
  build();
  for (int i = 0; i < builds; ++i) timing.measure("vertical_setup", device, build);
  auto apply = [&] {
    mesh->run_block_jobs([&](size_t b) {
      auto out = columns[b]->apply(inputs[b]);
      // Charge the combination write. Projection and the shared final
      // state packing are already in the horizontal action measurement.
      outputs[b].add_(out);
    });
  };
  for (size_t b = 0; b < vars.size(); ++b)
    outputs[b] = torch::zeros_like(inside(inputs[b], *mesh->blocks[b]->pcoord));
  for (int i = 0; i < 3; ++i) apply();
  for (int i = 0; i < samples; ++i) timing.measure("vertical_action", device, apply);
  size_t coefficients = 0;
  for (const auto& column : columns) coefficients += column->coefficient_bytes();
  const auto memory = device_memory(device, true);
  for (const auto& out : outputs)
    TORCH_CHECK(out.isfinite().all().item<bool>(), "nonfinite vertical probe result");
  const auto& a = timing.samples.at("vertical_action");
  const auto& s = timing.samples.at("vertical_setup");
  fs::create_directories(output);
  std::ofstream f(output / ("rank-" + std::to_string(rank) + ".json"));
  f << std::setprecision(17) << "{\"rank\":" << rank << ",\"device\":\"" << device.str()
    << "\",\"time\":" << time
    << ",\"execution\":\"eager\",\"result_role\":\""
    << args.get("--result-role", "unclassified")
    << "\",\"vertical_action_seconds\":" << a.seconds/a.count
    << ",\"vertical_setup_seconds\":" << s.seconds/s.count
    << ",\"action_samples\":" << a.count << ",\"setup_samples\":" << s.count
    << ",\"exchange_seconds\":0,\"vertical_coefficient_bytes\":" << coefficients
    << ",\"peak_allocated_bytes\":" << memory.peak_allocated
    << ",\"peak_reserved_bytes\":" << memory.peak_reserved
    << ",\"cuda_free_at_end_bytes\":" << memory.runtime_free
    << ",\"cuda_total_bytes\":" << memory.runtime_total << "}\n";
  std::cout << "separate vertical probe rank=" << rank << " action_samples=" << a.count
            << " setup_samples=" << s.count << " exchange=0" << '\n';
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
  const auto result_role = args.get("--result-role", "unclassified");
  TORCH_CHECK(result_role == "screen-only" || result_role == "gate-candidate" ||
              result_role == "unclassified", "unexpected timing result role");
  const bool implicit = method == "ark3";
  TORCH_CHECK(!deck.empty() && !case_dir.empty() && (method == "rk3s4" || implicit),
              "specify --deck, --output and --method rk3s4|ark3");
  TORCH_CHECK(args.get("--execution", "eager") == "eager", "only eager is supported");
  const bool cuda = args.get("--device", "cuda") == "cuda";
  TORCH_CHECK(!cuda || torch::cuda::is_available(), "CUDA requested but unavailable");
  auto configure = [&](bool on_cuda) {
    auto opts = MeshOptionsImpl::from_yaml(deck);
    opts->blocks_per_process(args.number("--blocks-per-process", "1"));
    opts->block()->intg()->type("rk3s4");
    opts->block()->intg()->cfl(args.number("--cfl", "1.4"));
    opts->block()->intg()->tlim(-1.);
    opts->block()->intg()->nlim(-1);
    opts->block()->execution("eager");
    opts->block()->outputs().clear();  // identical I/O policy, snapshots outside timing
    auto lay = opts->block()->layout();
    lay->device(on_cuda ? "cuda" : "cpu");
    if (on_cuda) lay->device_id(lay->local_rank());
    return opts;
  };
  auto opts = configure(cuda);
  auto lay = opts->block()->layout();
  auto device = cuda ? torch::Device(torch::kCUDA, lay->local_rank()) : torch::Device(torch::kCPU);
  auto mesh = Mesh(opts);
  mesh->to(device, torch::kFloat64);
  auto config = YAML::LoadFile(deck);
  if (args.get("--validate-action") == "true") {
    TORCH_CHECK(args.get("--checkpoint").empty(), "action validation runs before checkpoints");
    auto ref = Mesh(configure(false));
    ref->to(torch::kCPU, torch::kFloat64);
    validate_action(mesh, ref, config, case_dir, lay->process_rank(), result_role);
    return 0;
  }
  MeshVariables vars(mesh->blocks.size());
  double t = 0.;
  int cycle = 0;
  initialize(mesh, vars, config, args.get("--checkpoint"), t, cycle);
  mesh->set_cycle(cycle);
  if (args.get("--vertical-probe") == "true") {
    vertical_probe(mesh, vars, args, case_dir, lay->process_rank(), t);
    return 0;
  }
  if (args.get("--bare-exchange") == "true") {  // round 2 follow-up: the halo exchange alone
    Timing probe_timing;
    bare_exchange_probe(mesh, vars, args.number("--probe-samples", "30"),
                        args.get("--exchange-capture") == "true",
                        args.get("--exchange-split") == "true", device, case_dir,
                        lay->process_rank(), probe_timing);
    return 0;
  }
  if (args.get("--substep-probe") == "true" &&
      (args.get("--fast-operator") == "B" || args.get("--fast-operator") == "FB")) {
    // round 3 step 0 (b): variant B; FB = the split-explicit forward-backward substep (item 3)
    Timing probe_timing;
    variant_b_probe(mesh, vars, args.number("--probe-samples", "30"), args.number("--probe-dt", "100"),
                    device, case_dir, lay->process_rank(), probe_timing, args.get("--fast-operator") == "FB");
    return 0;
  }
  if (args.get("--substep-probe") == "true") {  // round 2 step 2: s on the live state
    Timing probe_timing;
    substep_probe(mesh, vars, args.number("--substeps", "4"), args.number("--probe-samples", "30"),
                  args.number("--probe-dt", "100"), device, case_dir, lay->process_rank(),
                  probe_timing);
    return 0;
  }
  if (config["reactions"])
    mesh->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(deck));
  MeshArk ark(mesh);
  const auto mesh_memory = device_memory(device, true);
  const auto proc_rank = lay->process_rank();
  const auto layout = mesh->blocks.front()->get_layout();
  auto max_global = [&](int value) { return ark.global(torch::tensor(value), true).item<int>(); };
  const double initial_time = t;
  const auto horizon = t + args.number("--seconds", "86400");
  const int step_limit = args.number("--steps", "0");
  const bool initialise_only = args.get("--initialize-only", "false") == "true";
  const double target = args.number("--acoustic-c", "4");
  const double output_interval = args.number("--virtual-output-interval", "1e4");
  const int warmup = args.number("--warmup-steps", "2");
  const bool profile = args.get("--profile", "false") == "true";
  TORCH_CHECK(!profile || (warmup > 0 && step_limit > warmup),
              "profiling requires warmup steps and a measured step window");
  Timing timing;
  timing.split_exchange = profile;
  ArkOptions solve;
  solve.rtol = args.number("--true-rtol", "1e-8");
  // "inf" turns the hard-clip rule off (floor only, clips reported)
  solve.hard_clip_relative = args.number("--hard-clip-relative", "1e-8");
  const auto phase_start = Timing::Clock::now();
  double step_seconds_total = 0.;
  double timed_simulated = 0.;
  int accepted = 0, timed_steps = 0, timed_attempts = 0, redo = 0, floors = 0;
  // implicit arm: what the native stage floor changed (see MeshArk::floor_state)
  int64_t floor_clipped_cells = 0, floor_hard_cells = 0;
  double floor_max_relative = 0.;
  int floored_states = 0;
  std::vector<int64_t> floor_clipped_cells_rows;
  std::vector<double> floor_max_relative_rows;
  int horizontal_wind_binding_steps = 0, native_remaining_binding_steps = 0;
  int timed_step_proposals = 0, timed_steps_with_retry = 0, timed_retry_signals = 0;
  double min_native_remaining_dt = std::numeric_limits<double>::infinity();
  std::vector<double> achieved, ks[4], residuals[4];
  std::map<std::string, int> causes, timed_causes;
  bool stable = true;
  while (!initialise_only && t < horizon && (!step_limit || accepted < step_limit)) {
    timing.active = accepted >= warmup;
    if (profile && accepted == warmup) {
      device_wait(device);
      if (layout->has_process_group()) layout->comm->barrier();
      device_profile(device, true);
    }
    // The control's achieved-C diagnostic does not choose its timestep.
    // Leave it outside the timed envelope and out of the control kernel trace.
    // ARK uses rates for its cap.
    double sound = !implicit && timing.active && !profile ? ark.rates(vars).sound : 0.;
    if (timing.active) device_wait(device);
    const auto start = Timing::Clock::now();
    const auto output = output_interval > 0. ? (std::floor(t / output_interval) + 1.) * output_interval
                                             : horizon;
    double dt;
    bool horizontal_wind_binding = false, native_remaining_binding = false;
    if (implicit) {
      const auto rates = ark.rates(vars, /*include_wind=*/true);
      sound = rates.sound;
      const double requested = std::min({target / sound, horizon - t, output - t});
      const double wind_dt = rates.wind > 0. ? 1.86 / rates.wind
                                             : std::numeric_limits<double>::infinity();
      const double native_dt = native_remaining_dt(mesh, vars);
      dt = std::min({requested, wind_dt, native_dt});
      horizontal_wind_binding = wind_dt < requested && wind_dt <= native_dt;
      native_remaining_binding = native_dt < requested && native_dt < wind_dt;
      if (timing.active) min_native_remaining_dt = std::min(min_native_remaining_dt, native_dt);
    } else {
      dt = std::min({mesh->max_time_step(vars), horizon - t, output - t});
    }
    if (!(dt > 0.) || !std::isfinite(dt)) { stable = false; break; }
    ArkStep result;
    if (!implicit) {
      for (int s = 0; s < 4; ++s)
        timing.measure("control_native_stage", device, [&] { mesh->forward(vars, dt, s); });
      floors += max_global(floor_stage(mesh));
      int flag = mesh->check_redo(vars);
      if (flag != 0 || !ark.admissible(vars) || floors) {
        redo += flag != 0;
        stable = false;
        break;
      }
    } else {
      if (timing.active) ++timed_step_proposals;
      for (int trial = 0;; ++trial) {
        if (timing.active) ++timed_attempts;
        result = ark.attempt(vars, t, dt, timing, solve);
        floors += max_global(floor_stage(mesh));
        floor_clipped_cells += result.floor_clipped_cells;
        floor_hard_cells += result.floor_hard_cells;
        floor_max_relative = std::max(floor_max_relative, result.floor_max_relative);
        floored_states += result.floored_states;
        if (floor_clipped_cells_rows.size() < result.floor_clipped_cells_rows.size()) {
          floor_clipped_cells_rows.resize(result.floor_clipped_cells_rows.size(), 0);
          floor_max_relative_rows.resize(result.floor_max_relative_rows.size(), 0.);
        }
        for (size_t r = 0; r < result.floor_clipped_cells_rows.size(); ++r) {
          floor_clipped_cells_rows[r] += result.floor_clipped_cells_rows[r];
          floor_max_relative_rows[r] =
              std::max(floor_max_relative_rows[r], result.floor_max_relative_rows[r]);
        }
        // one rule for both arms: a clip above hard_clip_relative times the
        // row maximum counts against this CFL, as a floor mark does for the
        // control; round-off clips are reported only
        if (max_global(result.floor_hard_cells > 0)) { stable = false; break; }
        if (!result.retry_cause) break;
        ++causes[result.retry_cause];
        if (timing.active) {
          timed_steps_with_retry += trial == 0;
          ++timed_retry_signals;
          ++timed_causes[result.retry_cause];
        }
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
    device_wait(device);
    const double step_wall = Timing::elapsed(start);
    if (timing.active) {
      horizontal_wind_binding_steps += horizontal_wind_binding;
      native_remaining_binding_steps += native_remaining_binding;
      step_seconds_total += step_wall;
      timed_simulated += dt;
      ++timed_steps;
      if (implicit || !profile) achieved.push_back(dt * sound);
    }
    if (proc_rank == 0) {  // one line per accepted step, warm-up included
      std::cout << "step " << accepted << " wall=" << step_wall << " dt=" << dt
                << " C=" << (sound > 0. ? dt * sound : std::nan("")) << " timed=" << timing.active;
      if (implicit)
        std::cout << " k=" << result.iterations[1] << ',' << result.iterations[2] << ','
                  << result.iterations[3] << " floor_clipped=" << result.floor_clipped_cells
                  << " hard=" << result.floor_hard_cells << " max_rel=" << result.floor_max_relative;
      std::cout << std::endl;
    }
  }
  if (profile && timing.active) {
    device_wait(device);
    if (layout->has_process_group()) layout->comm->barrier();
    device_profile(device, false);
  }
  const auto end_memory = device_memory(device, true);

  if (stable && !args.get("--write-checkpoint").empty())
    write_checkpoint(args.get("--write-checkpoint"), mesh, vars, t, cycle);
  fs::create_directories(case_dir);
  std::ofstream out(case_dir / ("rank-" + std::to_string(proc_rank) + ".json"));
  TORCH_CHECK(out.good(), "could not open rank report");
  out << std::setprecision(17) << std::boolalpha
      << "{\"rank\":" << proc_rank << ",\"device\":\"" << device.str()
      << "\",\"execution\":\"eager\",\"result_role\":\""
      << result_role << "\",\"stable\":" << stable
      << ",\"rank_count\":" << lay->process_world_size()
      << ",\"timed_attempts\":" << timed_attempts
      << ",\"timed_step_proposals\":" << timed_step_proposals
      << ",\"timed_steps_with_retry\":" << timed_steps_with_retry
      << ",\"timed_retry_signals\":" << timed_retry_signals
      << ",\"accepted_steps\":" << timed_steps << ",\"steps_including_warmup\":" << accepted
      << ",\"simulated_seconds\":" << timed_simulated << ",\"end_time\":" << t
      << ",\"simulated_seconds_including_warmup\":" << t - initial_time
      << ",\"run_seconds\":" << Timing::elapsed(phase_start)
      << ",\"step_seconds\":" << (timed_steps ? step_seconds_total/timed_steps : 0.)
      << ",\"redo\":" << redo << ",\"interior_floor_clips\":" << floors
      << ",\"floor_clipped_cells\":" << floor_clipped_cells
      << ",\"floor_hard_cells\":" << floor_hard_cells
      << ",\"floor_hard_clip_relative\":" << solve.hard_clip_relative
      << ",\"floor_max_relative\":" << floor_max_relative
      << ",\"floored_states\":" << floored_states
      << ",\"floor_clipped_cells_rows\":";
  json_array(out, std::vector<double>(floor_clipped_cells_rows.begin(), floor_clipped_cells_rows.end()));
  out << ",\"floor_max_relative_rows\":";
  json_array(out, floor_max_relative_rows);
  out
      << ",\"horizontal_wind_binding_steps\":" << horizontal_wind_binding_steps
      << ",\"native_remaining_binding_steps\":" << native_remaining_binding_steps
      << ",\"min_native_remaining_dt_seconds\":";
  if (std::isfinite(min_native_remaining_dt)) out << min_native_remaining_dt;
  else out << "null";
  out << ",\"gmres_restart\":" << solve.restart
      << ",\"mesh_allocated_bytes\":" << mesh_memory.allocated
      << ",\"cuda_free_after_mesh_bytes\":" << mesh_memory.runtime_free
      << ",\"coefficient_bytes\":" << timing.coefficient_bytes
      << ",\"basis_capacity_bytes\":" << timing.basis_capacity_bytes
      << ",\"setup_peak_through_last_attempt_bytes\":" << timing.setup_peak_allocated_bytes
      << ",\"allocated_bytes\":" << end_memory.allocated
      << ",\"peak_allocated_bytes\":" << end_memory.peak_allocated
      << ",\"reserved_bytes\":" << end_memory.reserved
      << ",\"peak_reserved_bytes\":" << end_memory.peak_reserved
      << ",\"cuda_free_at_end_bytes\":" << end_memory.runtime_free
      << ",\"cuda_total_bytes\":" << end_memory.runtime_total << ",\"achieved_c\":";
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
  out << "},\"timed_retry_causes\":{";
  comma = "";
  for (auto const& [cause, count] : timed_causes) {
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
              << " floor_marked_attempts=" << floors << " floor_clipped_cells="
              << floor_clipped_cells << " floor_hard_cells=" << floor_hard_cells
              << " floor_max_relative=" << floor_max_relative << " floored_states="
              << floored_states << " stable=" << stable << " final_time=" << t << '\n';
    if (implicit) {
      auto name = [](size_t r) {
        return r == IDN ? std::string("density") : r == IPR ? std::string("energy")
             : r >= ICY ? "species" + std::to_string(r - ICY) : "momentum" + std::to_string(r - IVX);
      };
      std::cout << "Jupiter eager ark3 floor clips per row (cells, max relative):";
      for (size_t r = 0; r < floor_clipped_cells_rows.size(); ++r)
        if (floor_clipped_cells_rows[r])
          std::cout << ' ' << name(r) << '=' << floor_clipped_cells_rows[r] << ','
                    << floor_max_relative_rows[r];
      std::cout << '\n';
    }
}
