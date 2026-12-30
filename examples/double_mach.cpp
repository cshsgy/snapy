// Mach-10 double Mach reflection on [0,4] x [0,1]. Compare three arithmetic
// modes in a Cartesian operator driver and two standard MeshBlock controls.
#include <snap/snap.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <snap/mesh/meshblock.hpp>

using namespace snap;
using torch::Tensor;

namespace {

constexpr int ng = 3;
constexpr double gamma_gas = 1.4, foot = 1. / 6.;
const double root3 = std::sqrt(3.);

struct Shock {
  Tensor x, y, behind, ahead, wall_mask;

  Shock(int nx, int ny, torch::TensorOptions state) {
    auto wide = state.dtype(torch::kFloat64);
    x = (torch::arange(-ng, nx + ng, wide) + .5) / ny;
    y = ((torch::arange(-ng, ny + ng, wide) + .5) / ny).unsqueeze(-1);
    auto conserved = [&](double rho, double vx, double vy, double pressure) {
      double energy =
          pressure / (gamma_gas - 1.) + .5 * rho * (vx * vx + vy * vy);
      return torch::tensor({rho, rho * vx, rho * vy, 0., energy}, wide)
          .to(state)
          .reshape({5, 1, 1, 1});
    };
    ahead = conserved(1.4, 0., 0., 1.);
    behind = conserved(8., 8.25 * root3 / 2., -8.25 / 2., 116.5);
    wall_mask = x >= foot;
  }

  Tensor incident(Tensor const& height, double t) const {
    return torch::where(x < foot + (height + 20. * t) / root3, behind, ahead);
  }

  void apply(Tensor u, double t) const {
    u.narrow(3, 0, ng).copy_(behind);
    int last = u.size(3) - ng;
    u.narrow(3, last, ng).copy_(u.narrow(3, last - 1, 1).clone());
    auto mirror = u.narrow(2, ng, ng).flip({2});
    mirror[IVY].neg_();
    u.narrow(2, 0, ng).copy_(torch::where(wall_mask, mirror, behind));
    auto top = u.size(2) - ng;
    u.narrow(2, top, ng).copy_(incident(y.narrow(0, top, ng), t));
  }
};

// A strip reads its neighbours from the same global stage state. Its face
// flux at a strip boundary has the full PLM stencil on both sides.
struct CartesianRhs {
  MeshBlock block;
  int nx, ny, strip;
  torch::ScalarType face_type;

  Tensor operator()(Tensor const& u) const {
    auto& hydro = block->phydro;
    auto rhs = torch::empty({5, 1, ny, nx}, u.options());
    for (int j = 0; j < ny; j += strip) {
      auto tile = u.narrow(2, j, strip + 2 * ng).contiguous();
      auto w = hydro->peos->compute("U->W", {tile}).to(face_type);
      auto difference = [&](int dim) {
        auto recon = dim == 3 ? hydro->precon1 : hydro->precon23;
        auto lr = recon->forward(w, dim);
        auto flux = torch::empty_like(w);
        hydro->priemann->forward(lr[ILT], lr[IRT], dim, flux);
        // Promote shared face fluxes before subtracting in the conserved dtype.
        auto f = flux.narrow(2, ng, strip + (dim == 2))
                     .narrow(3, ng, nx + (dim == 3))
                     .to(u.scalar_type());
        auto length = f.size(dim) - 1;
        return f.narrow(dim, 0, length) - f.narrow(dim, 1, length);
      };
      rhs.narrow(2, j, strip).copy_(difference(3) + difference(2));
    }
    return rhs;
  }
};

int run(int argc, char** argv) {
  TORCH_CHECK(argc >= 7 && argc <= 9,
              "usage: double_mach.release DECK cpu|cuda "
              "fp64|mixed|fp32|mesh-fp64|mesh-fp32 "
              "NY STEPS WARMUP [STRIP_ROWS [DENSITY.f64]]; "
              "use STEPS=0 WARMUP=0 to evolve to t=0.2");
  torch::NoGradGuard no_grad;
  std::string mode = argv[3];
  bool mesh_split = mode == "mesh-fp32";
  bool mesh_step = mesh_split || mode == "mesh-fp64";
  TORCH_CHECK(mesh_step || mode == "fp64" || mode == "mixed" || mode == "fp32",
              "bad mode");
  int ny = std::stoi(argv[4]), steps = std::stoi(argv[5]),
      warmup = std::stoi(argv[6]);
  int default_strip = !mesh_step && ny % 256 == 0 ? 256 : ny;
  int strip = argc >= 8 ? std::stoi(argv[7]) : default_strip;
  TORCH_CHECK(ny >= 8 && strip >= 4 && ny % strip == 0 && steps >= 0 &&
                  warmup >= 0 && (steps || !warmup),
              "invalid grid or step count");
  TORCH_CHECK(!mesh_step || strip == ny, "a mesh control uses one whole block");
  int nx = 4 * ny;
  auto state_type = mode == "fp32" ? torch::kFloat32 : torch::kFloat64;
  auto face_type = mode == "fp64" ? torch::kFloat64 : torch::kFloat32;
  torch::Device device(argv[2]);
  auto options = MeshBlockOptionsImpl::from_yaml(argv[1]);
  auto coord = options->coord();
  TORCH_CHECK(coord->nghost() == ng && coord->nx3() == 1,
              "double Mach reflection uses a 2D grid with three ghost cells");
  coord->nx1(nx).nx2(strip).x2max(double(strip) / ny);
  coord->global_nx1(nx).global_nx2(strip).global_x2max(double(strip) / ny);
  // Older benchmark decks omitted this key and used split pressure in
  // mesh-fp32.
  options->hydro()->perturbation_flux(
      mesh_split &&
      YAML::LoadFile(argv[1])["dynamics"]["perturbation-flux"].as<bool>(true));
  if (mesh_step) {
    options->hydro()->eos()->type() = "ideal-moist";
    options->hydro()->anomaly() = mesh_split;
    options->hydro()->precision() = mesh_split ? "float32" : "float64";
  }
  auto block = MeshBlock(options);
  block->to(device, state_type);
  CartesianRhs rhs{block, nx, ny, strip, face_type};
  Shock shock(nx, ny, torch::TensorOptions().device(device).dtype(state_type));
  auto u = shock.incident(shock.y, 0.).contiguous();
  Tensor predictor;
  Variables vars;
  if (mesh_step) {
    // Seed both production controls from the uniform upstream gas. Its density
    // and internal energy define the spatially constant anomaly reference.
    auto base = shock.ahead.expand_as(u).contiguous();
    vars["hydro_w"] = block->phydro->peos->compute("U->W", {base});
    block->initialize(vars);
    if (mesh_split) {
      auto ref = block->phydro->u_ref().reshape({2, -1}).select(1, 0);
      for (auto val : {shock.behind, shock.ahead}) {
        val[IDN].sub_(ref[0]);
        val[IPR].sub_(ref[1]);
      }
    }
    u = vars.at("hydro_u");
    u.copy_(shock.incident(shock.y, 0.));
  } else {
    predictor = u.clone();
  }
  auto interior = [&](Tensor const& a) {
    return a.narrow(2, ng, ny).narrow(3, ng, nx);
  };
  int end_steps = std::ceil(.2 * 32. * ny);
  double dt = .2 / end_steps;
  int count = steps == 0 ? end_steps : steps;
  auto advance = [&](int i) {
    if (mesh_step) {
      block->cycle = i + 1;
      double offset = 0.;
      for (int stage = 0; stage < block->pintg->stages.size(); ++stage) {
        shock.apply(u, (i + offset) * dt);
        block->forward(vars, dt, stage);
        // The moving inflow follows the same RK combination as the state.
        const auto& weights = block->pintg->stages[stage];
        offset = weights.wght1() * offset + weights.wght2();
      }
      // The prescribed dt and endpoint diagnostics use conserved variables.
      TORCH_CHECK(block->check_redo(vars, /*refresh_primitives=*/false) == 0,
                  "production step rejected at ", i);
      TORCH_CHECK(!block->stop_requested(), "stopped by a signal at step ", i);
      return;
    }
    shock.apply(u, i * dt);
    auto du = rhs(u);
    auto current = interior(u), candidate = interior(predictor);
    torch::add_out(candidate, current, du, dt * ny);
    shock.apply(predictor, (i + 1) * dt);
    // Heun: U[n+1] = U[n] + (dt / 2) * (RHS[n] + RHS[predictor]).
    current.add_(du.add_(rhs(predictor)), .5 * dt * ny);
  };
  for (int i = 0; i < warmup; ++i) advance(i);
  auto sync = [&]() {
    if (device.is_cuda()) torch::cuda::synchronize(device.index());
  };
  sync();
  auto start = std::chrono::steady_clock::now();
  for (int i = warmup; i < warmup + count; ++i) advance(i);
  sync();
  double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto state =
      interior(mesh_split ? block->phydro->total_u(u) : u).to(torch::kFloat64);
  auto rho = state[IDN];
  auto pressure =
      (gamma_gas - 1.) *
      (state[IPR] - .5 * state.narrow(0, IVX, 3).square().sum(0) / rho);
  TORCH_CHECK(state.isfinite().all().item<bool>() &&
                  rho.min().item<double>() > 0. &&
                  pressure.min().item<double>() > 0.,
              "nonphysical final state");
  if (argc == 9) {
    auto data = rho.cpu().contiguous();
    std::ofstream output(argv[8], std::ios::binary);
    output.write(reinterpret_cast<char const*>(data.data_ptr<double>()),
                 data.nbytes());
    TORCH_CHECK(output.good(), "could not write density");
  }
  std::cout << std::setprecision(12) << "{\"mode\":\"" << mode
            << "\",\"nx\":" << nx << ",\"ny\":" << ny << ",\"strip\":" << strip
            << ",\"steps\":" << count << ",\"warmup\":" << warmup
            << ",\"time\":" << (warmup + count) * dt
            << ",\"seconds\":" << seconds
            << ",\"cells_per_second\":" << double(nx) * ny * count / seconds
            << ",\"rho_min\":" << rho.min().item<double>()
            << ",\"rho_max\":" << rho.max().item<double>()
            << ",\"p_min\":" << pressure.min().item<double>();
  if (mesh_step) {
    auto execution = block->execution_report();
    std::cout << std::boolalpha << ",\"redo\":" << options->redo()
              << ",\"perturbation_flux\":"
              << options->hydro()->perturbation_flux();
    std::cout << ",\"graph_captures\":" << execution.at("captures")
              << ",\"graph_replays\":" << execution.at("replays");
  }
  std::cout << "}\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
