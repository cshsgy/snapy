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
// With split, the exchange is also run as pack (begin_exchange), transfer
// (launch_exchange and the host wait) and unpack (finalize_exchange), each
// timed between device syncs, eager and with pack and unpack replayed from
// CUDA graphs around the host transfer; both are checked bitwise against the
// eager exchange from the same seed.
void bare_exchange_probe(Mesh mesh, MeshVariables& vars, int samples, bool capture, bool split,
                         const torch::Device& device, const std::filesystem::path& output,
                         int rank, Timing& timing);
// Round 3 step 0 (b): the substep with variant B's fast operator (upwind5 per
// characteristic, Godunov flux) and the captured exchange rounds; per rank
// T_stage, T_once, the compute, the exchange (eager and captured), T_sub with
// two exchanges (gating) and one (non-gating), and the S = 1.5 bound at rho
// 3.0 for n 11 and 12 from the same rank's T_stage and T_once.
void variant_b_probe(Mesh mesh, MeshVariables& vars, int samples, double dt,
                     const torch::Device& device, const std::filesystem::path& output,
                     int rank, Timing& timing, bool fb = false);
}
