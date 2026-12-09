#pragma once

// C/C++
#include <array>
#include <string>

// torch
#include <torch/torch.h>

namespace snap {

//! the quantities with a fixed dtype contract (V3 lane X, section 6)
enum class Quantity {
  kHydroState,   // hydro_u, anomaly form
  kBackup,       // u0, s0: always the storage dtype
  kScalarState,  // scalar_s
  kFlux,         // reconstructed faces and their fluxes
  kReference,    // reference and geometry masters
  kPrimitive,    // hydro_w totals
  kImplicit,     // vertical implicit solve; storage: its FP64 stage
  kCount
};

struct DtypeRow {
  torch::Dtype storage, compute;
};

//! One table of dtypes per quantity, built once from dynamics.precision and
//! integration.implicit-precision. The reference is stored FP64 and cast per
//! use. MPS has no FP64: every FP64 row holds FP32 there.
class PrecisionPolicy {
 public:
  explicit PrecisionPolicy(std::string const& precision = "float64",
                           torch::Device device = torch::kCPU,
                           std::string const& implicit = "auto",
                           bool perturbation = false)
      : _fp32(precision == "float32"), _perturbation(perturbation) {
    auto const w = wide(device);
    auto narrow = _fp32 ? torch::kFloat32 : w;
    _rows.fill({w, w});
    // Round the face solve once. Conserved state, flux differences and every
    // RK stage retain the wide dtype, including the evolving anomalies.
    _rows[static_cast<int>(Quantity::kFlux)] = {narrow, narrow};
    _rows[static_cast<int>(Quantity::kReference)].compute = narrow;
    _rows[static_cast<int>(Quantity::kImplicit)].compute = narrow;
    if (implicit != "auto")  // float32 or float64 overrides the block
      _rows[static_cast<int>(Quantity::kImplicit)].compute =
          implicit == "float32" ? torch::kFloat32 : w;
    // dynamics.perturbation with float32 (lane 2): the stored state is the
    // perturbation in FP32, as are its backups, primitives and fluxes; the
    // reference stays FP64 and is cast once at its readers (TensorCastCache)
    if (_fp32 && perturbation)
      for (auto q : {Quantity::kHydroState, Quantity::kBackup,
                     Quantity::kScalarState, Quantity::kPrimitive})
        _rows[static_cast<int>(q)] = {narrow, narrow};
  }

  //! the widest dtype a device holds: FP64, except FP32 on MPS (no FP64)
  static torch::Dtype wide(torch::Device device) {
    return device.is_mps() ? torch::kFloat32 : torch::kFloat64;
  }

  bool fp32() const { return _fp32; }
  //! the FP32 perturbation mode: state, backups, primitives, fluxes and the
  //! register's booking all in FP32 (the reference and grid masters FP64)
  bool fp32_perturbation() const { return _fp32 && _perturbation; }
  DtypeRow const& row(Quantity q) const { return _rows[static_cast<int>(q)]; }
  torch::Dtype storage(Quantity q) const { return row(q).storage; }
  torch::Dtype compute(Quantity q) const { return row(q).compute; }
  //! x in the compute (cast) or storage (store) dtype of q; x if it already is
  torch::Tensor cast(Quantity q, torch::Tensor const& x) const {
    return x.to(compute(q));
  }
  torch::Tensor store(Quantity q, torch::Tensor const& x) const {
    return x.to(storage(q));
  }

 private:
  bool _fp32, _perturbation = false;
  std::array<DtypeRow, static_cast<int>(Quantity::kCount)> _rows;
};

}  // namespace snap
