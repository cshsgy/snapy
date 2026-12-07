#pragma once

#include "frozen_face.hpp"
#include "timing.hpp"

#include <snap/mesh/mesh.hpp>

namespace snap::lane_b {

struct PanelFlux {
  std::array<torch::Tensor, 2> rows;
};

// Frozen action on one block per cubed-sphere panel. Supply the accepted
// primitive state once per step attempt. Each application takes primitive
// pressure and horizontal velocity perturbations and returns conservative
// rows. The other primitive inputs are projected onto the acoustic subspace.
class FrozenSphere {
 public:
  FrozenSphere(Mesh mesh, const std::vector<torch::Tensor>& base);
  std::vector<PanelFlux> face_flux(const std::vector<torch::Tensor>& direction);
  std::vector<torch::Tensor> apply(const std::vector<torch::Tensor>& direction);
  size_t coefficient_bytes() const;
  Timing* timing = nullptr;

 private:
  struct Direction {
    Direction(size_t faces, int rows) : donors(faces), fan(faces, rows) {}
    std::vector<Donors> donors;
    FaceFactors fan;
    torch::Tensor device_donors, device_fan;
  };
  struct Block {
    std::array<std::unique_ptr<Direction>, 2> axes;
    torch::Tensor base, inverse_sound_square;
  };

  Mesh mesh_;
  std::vector<Block> blocks_;
};

}  // namespace snap::lane_b
