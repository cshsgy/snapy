#pragma once

#include <array>
#include <functional>
#include <torch/types.h>

namespace snap::lane_b {

inline constexpr double ark_diagonal = .435866521508459;
using Action = std::function<torch::Tensor(const torch::Tensor&)>;
using Sum = std::function<torch::Tensor(torch::Tensor)>;
using FullRhs = std::function<torch::Tensor(const torch::Tensor&, double, int)>;
using Admissible = std::function<bool(const torch::Tensor&)>;

struct ArkOptions {
  double rtol = 1e-8;
  int restart = 24;
  int max_iterations = 120;
};

struct ArkStep {
  torch::Tensor state;
  std::array<int, 4> iterations{};
  std::array<double, 4> relative_residual{};
  const char* retry_cause = nullptr;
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
