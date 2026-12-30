// snap
#include <snap/snap.h>

// snap
#include <snap/mesh/meshblock.hpp>

using namespace snap;

int main(int argc, char** argv) {
  std::string input_file = argc > 1 ? argv[1] : "shock.yaml";
  auto op = MeshBlockOptionsImpl::from_yaml(input_file);
  auto block = MeshBlock(op);

  torch::Device device(torch::kCPU);
  if (torch::cuda::is_available() && op->layout()->device() == "cuda") {
    std::cout << "Running on CUDA" << std::endl;
    int device_id = op->layout()->device_id();
    if (device_id < 0) device_id = op->layout()->local_rank();
    device = torch::Device(torch::kCUDA, device_id);
  }

  block->to(device);

  // initial conditions
  auto pcoord = block->pcoord;
  auto peos = block->phydro->peos;

  int nc1 = pcoord->options->nc1();
  int nc2 = pcoord->options->nc2();
  int nc3 = pcoord->options->nc3();
  int nvar = peos->nvar();

  auto w = torch::zeros(
      {nvar, nc3, nc2, nc1},
      torch::TensorOptions().dtype(torch::kFloat64).device(device));

  // The Sod diaphragm at x1 = 0 passes through the cylinder's center.
  auto left = pcoord->x1v < 0.;
  w[IDN].copy_(torch::where(left, 1.0, 0.125));
  w[IPR].copy_(torch::where(left, 1.0, 0.1));

  std::map<std::string, torch::Tensor> vars;

  // A radius-0.1 cylinder with a slip wall, extruded along x3.
  auto nodes = torch::meshgrid({pcoord->x3f, pcoord->x2f, pcoord->x1f}, "ij");
  auto phi = nodes[2].square() + nodes[1].square() - 0.01;
  block->set_embedded_boundary(
      EBGeometry::from_level_set(phi, pcoord->x1f, pcoord->x2f, pcoord->x3f));
  vars["hydro_w"] = w;

  block->initialize(vars);

  double current_time = 0.;
  block->make_outputs(vars, current_time);

  while (!block->stop(block->cycle, current_time)) {
    auto dt = block->max_time_step(vars);
    block->print_cycle_info(vars, current_time, dt);

    // main loop
    for (int stage = 0; stage < block->pintg->stages.size(); ++stage) {
      block->forward(vars, dt, stage);
    }

    int err = block->check_redo(vars);
    if (err > 0) continue;  // redo this step with smaller dt
    if (err < 0) break;     // terminate simulation

    // make outputs
    ++block->cycle;
    current_time += dt;
    block->make_outputs(vars, current_time);
  }

  return block->finalize(vars, current_time);
}
