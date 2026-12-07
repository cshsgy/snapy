#pragma once

#include "ark.hpp"
#include "sphere.hpp"

namespace snap::lane_b {

class MeshArk {
 public:
  explicit MeshArk(Mesh mesh);
  struct Rates { double sound = 0., wind = 0.; };
  Rates rates(MeshVariables const& vars, bool include_wind = false);
  ArkStep attempt(MeshVariables& vars, double t, double dt,
                  Timing& timing, const ArkOptions& options);
  bool admissible(MeshVariables const& vars) const;
  torch::Tensor global(torch::Tensor value, bool maximum = false) const;

 private:
  Mesh mesh_;
  std::vector<std::array<torch::Tensor, 2>> face_spacing_, face_normal_;
};

}  // namespace snap::lane_b
