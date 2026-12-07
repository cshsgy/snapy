#include "ark.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include <torch/torch.h>

using namespace snap::lane_b;

int main() {
  at::set_num_threads(1);
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  constexpr int blocks = 2, cells = 4, n = blocks * cells;
  auto a = torch::zeros({n, n}, opts);
  // One traveling characteristic on two blocks. The implicit stencil couples
  // the ends across both seams. The block-local preconditioner truncates these
  // two links and factors the donor line once.
  for (int i = 0; i < n; ++i) {
    a[i][i] = -1.4;
    a[i][(i + n - 1) % n] = 1.4;
  }
  auto d = -.27 * torch::eye(n, opts) + .04 * torch::ones({n, n}, opts);
  auto impulse = torch::linspace(-.1, .12, n, opts);
  auto base = torch::linspace(.8, 1.3, n, opts);
  const double time = 1.2, dt = .9;
  const double rate = 2.8;
  auto factors = factor_upwind_lines(torch::full({blocks, cells}, 1.4, opts),
                                      ark_diagonal * dt);
  int p_calls = 0;
  std::vector<torch::Tensor> stages;
  std::vector<double> times;
  auto rhs = [&](const torch::Tensor& u, double t, int stage) {
    TORCH_CHECK(stage == stages.size(), "stage sequence");
    stages.push_back(u.clone());
    times.push_back(t);
    return (a + d).mv(u) + t * impulse;
  };
  auto apply = [&](const auto& q) { return a.mv(q); };
  auto precondition = [&](const auto& v) {
    ++p_calls;
    auto line = v.view({blocks, cells});
    return sweep_upwind_lines({line, torch::zeros_like(line)}, factors)[0].flatten();
  };
  auto sum = [](auto x) { return x; };
  auto positive = [](const auto& u) { return u.isfinite().all().template item<bool>(); };
  auto result = ark3_step(base, time, dt, rhs, apply, precondition, sum, positive,
                          rate, ArkOptions{8e-15, 16, 32});
  TORCH_CHECK(!result.retry_cause, "unexpected retry");
  TORCH_CHECK(result.iterations[0] == 0 && result.iteration_count() > 0 && p_calls > 0,
              "direct first stage and nonzero Krylov work expected");

  // Independently assemble stage states with dense solves. Values are the
  // ARK324L2SA tableau, including the nonmonotone explicit source times.
  const double e[4][4]{
      {}, {.8717330430169179988},
      {.5275890119763004116, .07241098802369958844},
      {.3990960076760701321, -.4375576546135194437, 1.038461646937449312}};
  const double i[4][4]{
      {}, {.4358665215084589994, .4358665215084589994},
      {.2576482460664272458, -.09351476757488624522, .4358665215084589994},
      {.1876410243467238252, -.5952974735769549480, .9717899277217721235,
       .4358665215084589994}};
  const double t[4]{time, time + dt*.8717330430169179988, time + dt*.6, time + dt};
  std::vector<torch::Tensor> f, g;
  auto exact = base.clone();
  double stage_error = 0.;
  for (int s = 0; s < 4; ++s) {
    auto b = torch::zeros_like(base);
    for (int j = 0; j < s; ++j) b += dt * (e[s][j] * f[j] + i[s][j] * g[j]);
    auto q = torch::linalg_solve(torch::eye(n, opts) - dt * i[s][s] * a, b);
    auto y = base + q;
    stage_error = std::max(stage_error, (y - stages.at(s)).abs().max().item<double>());
    TORCH_CHECK(std::abs(t[s] - times.at(s)) < 1e-14, "source stage time mismatch");
    auto full = (a + d).mv(y) + t[s] * impulse;
    g.push_back(a.mv(q));
    f.push_back(full - g.back());
    exact += dt * i[3][s] * full;
  }
  double error = (result.state - exact).abs().max().item<double>();
  std::cout << std::setprecision(12) << "ARK dense CPU: blocks=" << blocks
            << " stage_max_abs=" << stage_error << " step_max_abs=" << error
            << " iterations=" << result.iterations[0] << ',' << result.iterations[1]
            << ',' << result.iterations[2] << ',' << result.iterations[3]
            << " total_k=" << result.iteration_count() << std::endl;
  if (stage_error > 5e-14 || error > 5e-14) {
    std::cerr << "FAIL: ARK stages or final state differ from dense reference\n";
    return 1;
  }
}
