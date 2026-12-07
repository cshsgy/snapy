#pragma once

#include <array>
#include <algorithm>
#include <utility>
#include <vector>

#include <snap/recon/recon_point.h>
#include <snap/riemann/riemann_kernels.h>

namespace snap::lane_b {

constexpr int kPrimitiveRows = ICY;
constexpr int kStencil = 5;
using Stencil = std::array<double, kStencil>;
using Primitive = std::array<double, kPrimitiveRows>;

// Derivative of the frozen branch, evaluated at the face's base state.
struct Tangent {
  double value, derivative;
  explicit Tangent(double x = 0, double dx = 0) : value(x), derivative(dx) {}
  Tangent& operator+=(Tangent b) {
    value += b.value;
    derivative += b.derivative;
    return *this;
  }
  Tangent& operator-=(Tangent b) {
    value -= b.value;
    derivative -= b.derivative;
    return *this;
  }
};

inline Tangent operator+(Tangent a, Tangent b) { return a += b; }
inline Tangent operator-(Tangent a, Tangent b) { return a -= b; }
inline Tangent operator-(Tangent a) { return Tangent(-a.value, -a.derivative); }
inline Tangent operator*(Tangent a, Tangent b) {
  return Tangent(a.value * b.value, a.derivative * b.value + a.value * b.derivative);
}
inline Tangent operator/(Tangent a, Tangent b) {
  const double value = a.value / b.value;
  return Tangent(value, (a.derivative - value * b.derivative) / b.value);
}

struct FaceThermo {
  double energy, gamma, sound_speed;
};

struct Reconstructed {
  Stencil tangent;
  double value;
};

inline Reconstructed freeze_weno(const Stencil& values, const double* table, bool scale) {
  double phi[kStencil]{};
  const double vscale = weno_scale<kStencil>(values.data(), 1, scale, phi);
  // The primal zero-scale branch returns zero. For the acoustic tangent at
  // uniform zero velocity use the smooth linear weights (phi = 0).
  const auto [a, b, c] = weno5_weights(phi, table);
  const double total = a + b + c;
  Reconstructed frozen{};
  for (int j = 0; j < kStencil; ++j)
    frozen.tangent[j] =
        (a * table[j] + b * table[j + 5] + c * table[j + 10]) / total;
  frozen.value = vscale == 0 ? 0 : weno5_weighted(phi, vscale, table);
  return frozen;
}

inline Reconstructed freeze_weno(const Stencil& values, bool plus, bool scale) {
  double table[SchemeTraits<Scheme::weno5>::ncoeff];
  for (int i = 0; i < SchemeTraits<Scheme::weno5>::ncoeff; ++i)
    table[i] = kUniformWeno5(i, plus);
  return freeze_weno(values, table, scale);
}

struct Fan {
  HllcSpeeds<double> waves;
  bool left_contact;
  bool pressure_active;
};

inline Fan freeze_fan(const double* left, const double* right, FaceThermo l,
                      FaceThermo r, FaceAxes axes) {
  auto speeds = hllc_speeds(left, right, l.gamma, r.gamma, l.sound_speed,
                           r.sound_speed, axes.x, 1, 0.);
  auto contact = hllc_contact(left, right, speeds.rel_left, speeds.rel_right,
                              axes.x, 1);
  return {speeds, contact.speed >= 0., contact.pressure > 0.};
}

template <typename T>
void evaluate_frozen_fan(T* output, const T* left, const T* right,
                         T il, T ir, const Fan& fan, FaceAxes axes, int ny,
                         T* face_pressure = nullptr) {
  const auto& s = fan.waves;
  auto [contact, pressure] = hllc_contact(
      left, right, left[axes.x] - T(s.left), right[axes.x] - T(s.right),
      axes.x, 1);
  // Only the wave speeds and the branches are constant. In particular the
  // derivative of contact (S*) survives the S* >= 0 tie at rest.
  if (!fan.pressure_active) pressure = T(0.);
  if (face_pressure) *face_pressure = pressure;
  hllc_flux_in_fan(output, left, right, il, ir, T(s.clipped_left),
                   T(s.clipped_right), left[axes.x] - T(s.clipped_left),
                   right[axes.x] - T(s.clipped_right), contact, pressure,
                   fan.left_contact, axes, ny, 1, 1, T(0.), false);
}

// Face factors map reconstructed density, velocity and pressure in the
// face-normal frame to conservative flux rows. Composition is held fixed
// during the acoustic perturbation, but species fluxes respond to it.
class FaceFactors {
 public:
  FaceFactors(size_t faces, int rows)
      : rows_(rows), response_(faces * 2 * kPrimitiveRows * rows) {}

  void build(size_t face, const double* left, const double* right, FaceThermo l,
             FaceThermo r, int dim, std::vector<Tangent>& work,
             bool append_pressure = false) {
    const auto axes = face_axes(dim);
    const auto fan = freeze_fan(left, right, l, r, axes);
    auto* wl = work.data();
    auto* wr = wl + rows_;
    auto* flux = wr + rows_;
    for (int row = 0; row < rows_; ++row) {
      wl[row] = Tangent(left[row]);
      wr[row] = Tangent(right[row]);
    }
    // At fixed composition IdealMoist has I = p/(gamma - 1) + rho*u0_mix.
    const double lp = 1. / (l.gamma - 1.);
    const double rp = 1. / (r.gamma - 1.);
    const double ld = (l.energy - lp * left[IPR]) / left[IDN];
    const double rd = (r.energy - rp * right[IPR]) / right[IDN];
    for (int side = 0; side < 2; ++side) {
      auto* w = side == 0 ? wl : wr;
      for (int row = 0; row < kPrimitiveRows; ++row) {
        w[row].derivative = 1.;
        evaluate_frozen_fan(flux, wl, wr,
                            Tangent(l.energy, side == 0 ?
                                ld * (row == IDN) + lp * (row == IPR) : 0.),
                            Tangent(r.energy, side == 1 ?
                                rd * (row == IDN) + rp * (row == IPR) : 0.),
                            fan, axes, rows_ - ICY - int(append_pressure),
                            append_pressure ? flux + rows_ - 1 : nullptr);
        auto* column = data(face, side, row);
        for (int i = 0; i < rows_; ++i) column[i] = flux[i].derivative;
        w[row].derivative = 0.;
      }
    }
  }

  const double* data(size_t face, int side, int row) const {
    return response_.data() + ((face * 2 + side) * kPrimitiveRows + row) * rows_;
  }

  void apply(size_t face, const double* left, const double* right,
             double* flux) const {
    std::fill_n(flux, rows_, 0.);
    for (int side = 0; side < 2; ++side)
      for (int col = 0; col < kPrimitiveRows; ++col) {
        const double weight = (side == 0 ? left : right)[col];
        const auto* column = data(face, side, col);
        for (int row = 0; row < rows_; ++row) flux[row] += weight * column[row];
      }
  }

  size_t bytes() const { return response_.capacity() * sizeof(double); }
  double* coefficients() { return response_.data(); }
  int64_t coefficient_count() const { return response_.size(); }
  void release() { std::vector<double>().swap(response_); }

 private:
  double* data(size_t face, int side, int row) {
    return const_cast<double*>(std::as_const(*this).data(face, side, row));
  }

  int rows_;
  std::vector<double> response_;
};

// Two five-point donor factors per primitive row. Flooring a reconstructed
// row sets its derivative to zero before face exchange; the clipped primal
// value still goes into the Riemann cache.
inline double floor_row(Reconstructed& face, double limit) {
  if (below_face_floor(face.value, limit)) face.tangent.fill(0.);
  face.value = std::max(face.value, limit);
  return face.value;
}

using Donors = std::array<std::array<Stencil, kPrimitiveRows>, 2>;

inline double apply_donor(const Stencil& coeff, const Stencil& values) {
  return _vvdot<kStencil>(coeff.data(), values.data());
}
}  // namespace snap::lane_b
