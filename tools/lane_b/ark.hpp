#pragma once

#include <array>
#include <functional>
#include <vector>
#include <torch/types.h>

namespace snap::lane_b {

inline constexpr double ark_diagonal = .435866521508459;
using Action = std::function<torch::Tensor(const torch::Tensor&)>;
using Sum = std::function<torch::Tensor(torch::Tensor)>;
using FullRhs = std::function<torch::Tensor(const torch::Tensor&, double, int)>;
// Tests a row-scaled state. With floor set (every stage state and the step
// output) the callee first applies the native floor to y in place, as the
// explicit control does at each of its stages; the base is tested as it is.
using Admissible = std::function<bool(torch::Tensor& y, bool floor)>;

struct ArkOptions {
  double rtol = 1e-8;
  // a floor clip larger than this times the row maximum counts against the
  // CFL (the solve's true rtol); smaller clips are round-off
  double hard_clip_relative = 1e-8;
  int restart = 30;
  int max_iterations = 120;
};

struct ArkStep {
  torch::Tensor state;
  std::array<int, 4> iterations{};
  std::array<double, 4> relative_residual{};
  const char* retry_cause = nullptr;
  // Native floor applied to the stage states and the output of this attempt:
  // interior cells changed, per row and in total; the largest change relative
  // to the row's maximum before the floor; cells whose change exceeds
  // hard_clip_relative (round-off clips below it are only reported).
  std::vector<int64_t> floor_clipped_cells_rows;
  std::vector<double> floor_max_relative_rows;
  int64_t floor_clipped_cells = 0;
  int64_t floor_hard_cells = 0;
  double floor_max_relative = 0.;
  int floored_states = 0;  // stage or output states with at least one clipped cell
  int iteration_count() const;
};

// All fields are row-scaled conservative vectors. sum is collective when
// there is more than one process. precondition is factored once for gamma*dt.
ArkStep ark3_step(const torch::Tensor& base, double time, double dt,
                  const FullRhs& full_rhs, const Action& frozen,
                  const Action& precondition, const Sum& sum,
                  const Admissible& admissible, double operator_rate,
                  const ArkOptions& options = {});

struct LineFactors {
  torch::Tensor inverse, carry;
};

LineFactors factor_upwind_lines(const torch::Tensor& speed_over_width, double alpha);
std::array<torch::Tensor, 2> sweep_upwind_lines(
    const std::array<torch::Tensor, 2>& characteristics, const LineFactors& factors);

}  // namespace snap::lane_b
