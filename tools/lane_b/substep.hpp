#pragma once
// Round 2 step 2: minimal substep-operator probe. Times the linearised HLLC
// acoustic flux on perturbations (torch tensor ops, no hand-written kernel)
// with the existing halo exchange, against one control stage, on the live
// mesh. Measures cost only; it is not a time integrator.
#include <filesystem>
#include <snap/mesh/mesh.hpp>
#include "timing.hpp"

namespace snap::lane_b {
void substep_probe(Mesh mesh, MeshVariables& vars, int substeps, int samples,
                   double dt, const torch::Device& device,
                   const std::filesystem::path& output, int rank, Timing& timing);
}
