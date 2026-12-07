#include "frozen_face.hpp"

#include <sys/resource.h>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace snap;
using namespace snap::lane_b;

constexpr double kDensity = 1.25;
constexpr double kSound = 2.;
constexpr double kGamma = 1.4;
constexpr double kPressure = kDensity * kSound * kSound / kGamma;
constexpr FaceThermo kThermo{kPressure / (kGamma - 1.), kGamma, kSound};
constexpr Primitive kRest{kDensity, 0., 0., 0., kPressure};

double mass_column(const FaceFactors& response, int side, int row) {
  return response.data(0, side, row)[IDN];
}

struct BlockMemory {
  BlockMemory(size_t faces, int rows)
      : reconstruction(faces), riemann(faces, rows) {}
  std::vector<Donors> reconstruction;
  FaceFactors riemann;
};
}  // namespace

extern "C" void lane_b_rest(double* out) {
  FaceFactors face(1, kPrimitiveRows);
  std::vector<Tangent> work(3 * kPrimitiveRows);
  face.build(0, kRest.data(), kRest.data(), kThermo, kThermo, 3, work);
  out[0] = mass_column(face, 0, IVX);
  out[1] = mass_column(face, 1, IVX);
  out[2] = mass_column(face, 0, IPR);
  out[3] = mass_column(face, 1, IPR);
}

// Extract both acoustic characteristic responses to an impulse in each of
// the two directions. One row is the right-going characteristic, the other
// is left-going. The face at i+1/2 reads cells i-2 through i+3. Leave an extra
// slot at the left so the caller can represent the divergence on i-3..i+3.
extern "C" void lane_b_stencil(double* out) {
  FaceFactors face(1, kPrimitiveRows);
  std::vector<Tangent> work(3 * kPrimitiveRows);
  face.build(0, kRest.data(), kRest.data(), kThermo, kThermo, 3, work);
  for (int direction : {0, 1}) {
    const double sign = direction == 0 ? 1. : -1.;
    auto* row = out + direction * 7;
    std::fill_n(row, 7, 0.);
    for (int side = 0; side < 2; ++side) {
      for (int col : {IDN, IVX, IPR}) {
        Stencil base;
        base.fill(kRest[col]);
        auto weights = freeze_weno(base, side == 0, true).tangent;
        double amount = col == IDN ? 1. :
                        col == IVX ? sign * kSound / kDensity : kSound * kSound;
        const auto* response = std::as_const(face).data(0, side, col);
        // Project the conservative result onto the same characteristic.
        const double characteristic =
            0.5 * ((kGamma - 1.) * response[IPR] / (kSound * kSound) +
                  sign * response[IVX] / kSound);
        for (int j = 0; j < kStencil; ++j)
          row[1 + side + j] += amount * weights[j] * characteristic;
      }
    }
  }
}

extern "C" void lane_b_floor(double* out) {
  const Stencil flat{-1., -1., -1., -1., -1.};
  auto face = freeze_weno(flat, true, true);
  out[0] = floor_row(face, 1.e-10);
  std::copy(face.tangent.begin(), face.tangent.end(), out + 1);
}

int main(int argc, char** argv) {
  if (argc != 2 || (std::string(argv[1]) != "1" && std::string(argv[1]) != "6")) {
    std::cerr << "usage: lane_b_memory {1|6}\n";
    return 2;
  }
  const int blocks = std::atoi(argv[1]);
  const int rows = kPrimitiveRows + 9;  // nine non-dry species in jupiter_gcm
  const size_t faces = 2 * 49 * 48 * 100;
  std::vector<std::unique_ptr<BlockMemory>> cache;
  std::vector<double> primal(rows);
  std::copy(kRest.begin(), kRest.end(), primal.begin());
  std::vector<Tangent> work(3 * rows);
  size_t coefficients = 0;
  for (int b = 0; b < blocks; ++b) {
    auto block = std::make_unique<BlockMemory>(faces, rows);
    for (size_t i = 0; i < faces; ++i) {
      auto& donor = block->reconstruction[i];
      for (int side = 0; side < 2; ++side)
        for (int j = 0; j < kPrimitiveRows; ++j) {
          Stencil base;
          base.fill(primal[j]);
          donor[side][j] = freeze_weno(base, side == 0, true).tangent;
        }
      block->riemann.build(i, primal.data(), primal.data(), kThermo, kThermo,
                           2, work);
    }
    coefficients += block->riemann.bytes() +
                    block->reconstruction.capacity() * sizeof(Donors);
    cache.push_back(std::move(block));
  }
  // Read an entry from every cache after the last block has been built.
  double check = 0.;
  for (auto& block : cache) {
    const FaceFactors& riemann = block->riemann;
    check += riemann.data(faces - 1, 0, IVY)[IDN] +
             block->reconstruction.back()[0][IDN][2];
  }
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 1;
#ifdef __APPLE__
  const auto rss = static_cast<long long>(usage.ru_maxrss);
#else
  const auto rss = static_cast<long long>(usage.ru_maxrss) * 1024;
#endif
  std::cout << "blocks=" << blocks << " horizontal_faces_per_block=" << faces
            << " coefficient_peak_bytes=" << coefficients
            << " coefficient_peak_GiB=" << coefficients / 1073741824.
            << " process_peak_rss_bytes=" << rss
            << " live_cache_check=" << check << '\n';
}

// Windy, stratified moist-face example. Verify an independent centered
// secant of the branch-restricted primal, with the left density floor active.
extern "C" void lane_b_windy(double* out) {
  constexpr int rows = kPrimitiveRows + 1;
  constexpr int dim = 3;
  const auto axes = face_axes(dim);
  std::array<double, rows> left{0.5, 0.8, 0.03, -0.1, 2.1, 0.01};
  std::array<double, rows> right{1.3, 0.7, 0.02, 0.05, 2., 0.02};
  constexpr double density_floor = 0.5;
  constexpr double raw_density = 0.4;
  Primitive dl{0., 0.6, 0.03, -0.1, -0.4};
  Primitive dr{-0.2, -0.1, 0.12, 0., 0.25};
  constexpr double energy_offset = -0.3;
  auto energy = [&](const auto& w) {
    return w[IPR] / (kGamma - 1.) + energy_offset * w[IDN];
  };
  auto thermo = [&](const auto& w) {
    return FaceThermo{energy(w), kGamma, std::sqrt(kGamma * w[IPR] / w[IDN])};
  };
  FaceFactors frozen(1, rows);
  std::vector<Tangent> work(3 * rows);
  frozen.build(0, left.data(), right.data(), thermo(left), thermo(right), dim, work);
  frozen.apply(0, dl.data(), dr.data(), out);
  const auto fan = freeze_fan(left.data(), right.data(), thermo(left), thermo(right), axes);
  std::array<double, rows> probes[2];
  for (int i = 0; i < 2; ++i) {
    const double h = (i == 0 ? -1. : 1.) * 6e-6;
    auto l = left, r = right;
    for (int row = 0; row < kPrimitiveRows; ++row) {
      l[row] += h * dl[row];
      r[row] += h * dr[row];
    }
    l[IDN] = std::max(density_floor, raw_density + h * 0.25);
    evaluate_frozen_fan(probes[i].data(), l.data(), r.data(), energy(l), energy(r),
                         fan, axes, 1);
  }
  for (int row = 0; row < rows; ++row)
    out[rows + row] = (probes[1][row] - probes[0][row]) / (2 * 6e-6);

  std::array<double, rows> primal, from_shared_fan;
  hllc_impl(primal.data(), left.data(), right.data(), energy(left), energy(right),
            kGamma, kGamma, thermo(left).sound_speed, thermo(right).sound_speed,
            dim, 1, 1, 1);
  evaluate_frozen_fan(from_shared_fan.data(), left.data(), right.data(),
                       energy(left), energy(right), fan, axes, 1);
  out[2 * rows] = 0.;
  for (int row = 0; row < rows; ++row)
    out[2 * rows] = std::max(out[2 * rows], std::abs(primal[row] - from_shared_fan[row]));
}

extern "C" void lane_b_zero_scale_fd(double* out) {
  Stencil a{1., 0., -2., 1., 1.}, b{0., 2., 1., -3., 4.};
  Stencil ab;
  for (int i = 0; i < kStencil; ++i) ab[i] = a[i] + b[i];
  for (int k = 0; k < 2; ++k) {
    const double eps = k == 0 ? 1e-5 : 1e-6;
    auto centered = [&](Stencil v) {
      Stencil high, low;
      for (int i = 0; i < kStencil; ++i) {
        high[i] = eps * v[i];
        low[i] = -eps * v[i];
      }
      return (freeze_weno(high, true, true).value -
              freeze_weno(low, true, true).value) / (2. * eps);
    };
    out[k] = centered(ab) - (centered(a) + centered(b));
  }
}
