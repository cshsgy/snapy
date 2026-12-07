#pragma once

#include "sphere.hpp"

#include <snap/hydro/gravity_work.hpp>
#include <snap/recon/x1_reference.hpp>

namespace snap::lane_b {

// Separate x1 timing operator for Jupiter's full reflecting columns. The
// reference pressure has a linear scan; the reference density ratios and the
// pressure-cell averaging stencil are held fixed (see README).
class FrozenColumn {
 public:
  FrozenColumn(MeshBlock block, const torch::Tensor& base);
  torch::Tensor apply(const torch::Tensor& primitive_direction) const;
  size_t coefficient_bytes() const;

 private:
  MeshBlock block_;
  int is_, ie_, rows_;
  double gravity_;
  FaceGrid grid_;
  HydroReferenceX1Operator scan_;
  CorrectedPEFactors pe_;
  torch::Tensor inverse_sound_square_, anchor_p_, anchor_rho_;
  torch::Tensor cell_density_ratio_, face_density_ratio_, keep_anomaly_;
  torch::Tensor area_, volume_;
  std::vector<Donors> donors_;
  FaceFactors fan_;
  torch::Tensor device_donors_, device_fan_;

  torch::Tensor horizontal_interior(torch::Tensor t) const;
};

}  // namespace snap::lane_b
