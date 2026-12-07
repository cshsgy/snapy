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
  struct FloorReport {
    std::vector<int64_t> cells_rows;  // interior cells changed, per conservative row
    std::vector<double> max_relative_rows;  // largest |change| / row max before, per row
    int64_t cells = 0;
    int64_t hard_cells = 0;  // cells with a change above hard_clip_relative * row max
    double max_relative = 0.;
  };
  //! Apply the native conserved limiter (the control's stage floor,
  //! EquationOfState::apply_conserved_limiter_ with whole_column) to every
  //! block of \p vars in place and report what it changed.
  FloorReport floor_state(MeshVariables& vars, double hard_clip_relative) const;
  torch::Tensor global(torch::Tensor value, bool maximum = false) const;

 private:
  Mesh mesh_;
  std::vector<std::array<torch::Tensor, 2>> face_spacing_, face_normal_;
};

}  // namespace snap::lane_b
