#include "ark.hpp"

#include "device.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace snap::lane_b {
namespace {

constexpr std::array<double, 4> weights{
    .18764102434672383, -.595297473576955, .9717899277217721, ark_diagonal};
constexpr std::array<double, 4> abscissae{0., 2. * ark_diagonal, .6, 1.};
constexpr double explicit_table[4][4] = {
    {},
    {.871733043016918},
    {.5275890119763004, .07241098802369959},
    {.39909600767607013, -.43755765461351944, 1.0384616469374493}};
constexpr double implicit_table[4][4] = {
    {},
    {ark_diagonal, ark_diagonal},
    {.25764824606642725, -.09351476757488625, ark_diagonal},
    {weights[0], weights[1], weights[2], weights[3]}};

double norm(const torch::Tensor& x, const Sum& sum) {
  return std::sqrt(sum(x.dot(x)).item<double>());
}

struct Solve {
  torch::Tensor q, gq;
  int iterations = 0;
  double residual = 0.;
  const char* failure = nullptr;
};

Solve gmres(const torch::Tensor& rhs, const torch::Tensor& base,
            double alpha, double rate, const Action& frozen,
            const Action& precondition, const Sum& sum, const ArkOptions& options) {
  Solve result{torch::zeros_like(rhs), torch::zeros_like(rhs)};
  auto system = [&](const torch::Tensor& q) { return q - alpha * frozen(q); };
  auto r = rhs.clone();  // exact residual for the zero initial guess
  const double denominator = std::max(alpha * rate * norm(base, sum), 1e-30);
  for (;;) {
    const double beta = norm(r, sum);
    result.residual = beta / (result.iterations == 0 ? denominator :
        std::max(alpha * rate * norm(base + result.q, sum), 1e-30));
    if (result.residual <= options.rtol) return result;
    if (!std::isfinite(result.residual)) {
      result.failure = "nonfinite_residual";
      return result;
    }
    if (result.iterations >= options.max_iterations) {
      result.failure = "iteration_limit";
      return result;
    }

    const int m = std::min(options.restart, options.max_iterations - result.iterations);
    auto basis = torch::empty({m + 1, rhs.numel()}, rhs.options());
    basis[0].copy_(r / beta);
    std::vector<std::vector<double>> h(m + 1, std::vector<double>(m));
    std::vector<double> cosine(m), sine(m), g(m + 1);
    g[0] = beta;
    int used = 0;
    for (int j = 0; j < m; ++j) {
      auto w = system(precondition(basis[j]));
      auto active = basis.slice(0, 0, j + 1);
      // One normal-path reduction for the classical Gram-Schmidt coefficients
      // and ||w||². Reorthogonalize near cancellation instead of trusting it.
      auto products = sum(torch::cat({active.mv(w), w.dot(w).view({1})}));
      auto dot = products.slice(0, 0, j + 1);
      auto host = products.cpu().contiguous();
      auto* p = host.data_ptr<double>();
      double length_squared = p[j + 1];
      double remainder = length_squared;
      for (int i = 0; i <= j; ++i) {
        h[i][j] = p[i];
        remainder -= p[i] * p[i];
      }
      w -= active.transpose(0, 1).mv(dot);
      if (remainder < .25 * length_squared) {
        auto correction = sum(active.mv(w));
        w -= active.transpose(0, 1).mv(correction);
        auto correction_host = correction.cpu().contiguous();
        for (int i = 0; i <= j; ++i) h[i][j] += correction_host.data_ptr<double>()[i];
        h[j + 1][j] = norm(w, sum);
      } else {
        h[j + 1][j] = std::sqrt(remainder);
      }

      const bool breakdown = h[j + 1][j] <=
          8 * std::numeric_limits<double>::epsilon() * std::sqrt(length_squared);
      if (!breakdown) basis[j + 1].copy_(w / h[j + 1][j]);
      for (int i = 0; i < j; ++i) {
        double a = h[i][j], b = h[i + 1][j];
        h[i][j] = cosine[i] * a + sine[i] * b;
        h[i + 1][j] = -sine[i] * a + cosine[i] * b;
      }
      double diagonal = std::hypot(h[j][j], h[j + 1][j]);
      ++result.iterations;
      if (!(diagonal > 0.) || !std::isfinite(diagonal)) {
        result.failure = "arnoldi_breakdown";
        return result;
      }
      cosine[j] = h[j][j] / diagonal;
      sine[j] = h[j + 1][j] / diagonal;
      h[j][j] = diagonal;
      g[j + 1] = -sine[j] * g[j];
      g[j] *= cosine[j];
      used = j + 1;
      if (breakdown || std::abs(g[j + 1]) <= options.rtol * denominator) break;
    }

    std::vector<double> y(used);
    for (int i = used - 1; i >= 0; --i) {
      double a = g[i];
      for (int j = i + 1; j < used; ++j) a -= h[i][j] * y[j];
      y[i] = a / h[i][i];
    }
    auto coeff = torch::tensor(y, torch::kFloat64).to(rhs.device());
    // Fixed linear right preconditioner: M^-1(V*y) = sum_i y_i M^-1(v_i).
    // Only V is retained, which avoids a second full-size Krylov basis.
    result.q += precondition(basis.slice(0, 0, used).transpose(0, 1).mv(coeff));
    result.gq = frozen(result.q);
    r = rhs - (result.q - alpha * result.gq);
  }
}

}  // namespace

int ArkStep::iteration_count() const {
  return std::accumulate(iterations.begin(), iterations.end(), 0);
}

ArkStep ark3_step(const torch::Tensor& base, double time, double dt,
                  const FullRhs& full_rhs, const Action& frozen,
                  const Action& precondition, const Sum& sum,
                  const Admissible& admissible, double operator_rate,
                  const ArkOptions& options) {
  TORCH_CHECK(base.dim() == 1 && base.scalar_type() == torch::kFloat64 &&
              base.numel() > 0, "ARK state must be a nonempty FP64 vector");
  TORCH_CHECK(dt > 0 && options.rtol > 0 && options.restart > 0 &&
              options.max_iterations > 0 && std::isfinite(operator_rate) &&
              operator_rate >= 0, "invalid ARK solve controls");
  ArkStep step{base};
  std::array<torch::Tensor, 4> f, g, l;
  torch::Tensor base_state = base;  // tested as is, never floored
  if (!admissible(base_state, false)) {
    step.retry_cause = "stage_positivity";
    return step;
  }
  l[0] = full_rhs(base, time, 0);
  g[0] = torch::zeros_like(base);  // G_n(base) = 0
  f[0] = l[0];
  for (int i = 1; i < 4; ++i) {
    auto b = torch::zeros_like(base);
    for (int j = 0; j < i; ++j) {
      b.add_(f[j], dt * explicit_table[i][j]);
      b.add_(g[j], dt * implicit_table[i][j]);
    }
    auto solve = gmres(b, base, dt * implicit_table[i][i], operator_rate,
                       frozen, precondition, sum, options);
    step.iterations[i] = solve.iterations;
    step.relative_residual[i] = solve.residual;
    if (solve.failure) {
      step.retry_cause = solve.failure;
      return step;
    }
    auto stage = base + solve.q;
    if (!admissible(stage, true)) {
      step.retry_cause = "stage_positivity";
      return step;
    }
    g[i] = solve.gq;
    l[i] = full_rhs(stage, time + abscissae[i] * dt, i);
    f[i] = l[i] - g[i];
  }
  // Both tableaux have the same output weights, so the partitions recombine.
  auto out = base.clone();
  for (int i = 0; i < 4; ++i) out.add_(l[i], dt * weights[i]);
  if (!admissible(out, true)) {
    step.retry_cause = "output_positivity";
    return step;
  }
  step.state = std::move(out);
  return step;
}

LineFactors factor_upwind_lines(const torch::Tensor& speed_over_width, double alpha) {
  auto courant = alpha * speed_over_width;
  auto inverse = (1. + courant).reciprocal();
  return {inverse.contiguous(), (courant * inverse).contiguous()};
}

std::array<torch::Tensor, 2> sweep_upwind_lines(
    const std::array<torch::Tensor, 2>& characteristics, const LineFactors& factors) {
  auto plus = characteristics[0].contiguous(), minus = characteristics[1].contiguous();
  auto p = torch::empty_like(plus), m = torch::empty_like(minus);
#ifdef USE_CUDA
  if (plus.is_cuda()) {
    cuda_lines(plus, minus, factors.inverse, factors.carry, p, m);
    return {p, m};
  }
#endif
  const int length = plus.size(-1);
  const auto* inv = factors.inverse.data_ptr<double>();
  const auto* carry = factors.carry.data_ptr<double>();
  const auto* a = plus.data_ptr<double>();
  const auto* b = minus.data_ptr<double>();
  auto* x = p.data_ptr<double>();
  auto* y = m.data_ptr<double>();
  for (int64_t start = 0; start < plus.numel(); start += length) {
    double forward = 0., back = 0.;
    for (int i = 0; i < length; ++i) {
      const auto f = start + i, r = start + length - 1 - i;
      forward = a[f] * inv[f] + forward * carry[f];
      back = b[r] * inv[r] + back * carry[r];
      x[f] = forward;
      y[r] = back;
    }
  }
  return {p, m};
}

}  // namespace snap::lane_b
