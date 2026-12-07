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

namespace snap::lane_b {
// Round 2 follow-up (Xi, 1796681275): the bare halo exchange of the
// perturbation rows at the mesh's ghost width, no operator. Timed eager
// (samples calls, device sync outside the stopwatch) and, with capture,
// replayed from one at::cuda::CUDAGraph capture of a single exchange taken on
// a side stream of the calling thread. A capture that throws, or whose replay
// does not reproduce the eager exchange, is reported as failed with the
// reason; it is never counted as a time.
void bare_exchange_probe(Mesh mesh, MeshVariables& vars, int samples, bool capture,
                         const torch::Device& device, const std::filesystem::path& output,
                         int rank, Timing& timing);
}
