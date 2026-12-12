#pragma once

// C/C++
#include <array>
#include <map>
#include <tuple>
#include <vector>

// torch
#include <torch/torch.h>

// snap
#include <snap/coord/coord_rotation.hpp>

namespace snap {

class FluxRegister;
class MeshBlockImpl;

//! V3 lane S, step (4) (S.rst rev 2.5 sections 4 and 10, phase 3): the
//! shared faces S hands to R's register.

//! Row 16r, the cubed-sphere panel seams: the block with the smaller global
//! rank owns a seam face (SeamOwner::lower_rank). The owner sends its face
//! rows, the total's and then each kept part's in kept_parts(dim) order
//! (R-4), with the momentum rows taken from its covariant face basis to the
//! global Cartesian frame. The non-owner maps them by the panel edge (along
//! the edge, reversed if CS_FACE_EDGES says so; every row times -1 where the
//! two normals are opposite), takes the momentum rows into its own covariant
//! face basis and replaces the received strip in the flux register. Intra-panel
//! edges are left alone (SeamOwner::self). A no-op off the cubed sphere.
//! Messages carry tag + the receiver's side.
//! mode: kSeamLowerOwns (the default, SeamOwner::lower_rank: the block with
//! the smaller global rank owns a seam face and the other takes its strip);
//! kSeamHigherOwns (the larger rank owns); kSeamBothRemote (the multirate's
//! symmetric substep reconcile: on a seam with a remote peer every side both
//! sends its strip and takes the peer's in the same seam_exchange, one
//! latency round; a same-process peer takes the lower-owns direction only,
//! because a block's take runs before a later block has posted); and
//! kSeamHigherLocal (the higher rank owns, same-process peers only: the
//! second pass that completes kSeamBothRemote, a no-op with one block per
//! rank). A taker's strip is replaced by the mapped peer strip.
enum SeamReconcileMode : int {
  kSeamLowerOwns = 0,
  kSeamHigherOwns = 1,
  kSeamBothRemote = 2,
  kSeamHigherLocal = 3,
};
void reconcile_panel_seams(FluxRegister& reg, MeshBlockImpl const* pmb,
                           int tag, int mode = kSeamLowerOwns);

//! the rotation operands of a block's panel-seam sides (metric at the face
//! points and face cosine), a function of the grid alone: reconcile_panel_seams
//! builds a side's once and reuses it every stage. Each is stamped with the
//! grid tensors it reads, so a grid that is moved, reallocated, given new
//! storage or edited in place rebuilds it. builds counts the side builds.
struct SeamRotationCache {
  //! one grid tensor as a side read it. The storage is held, so its address
  //! cannot be reused by another tensor while the stamp lives, and it is
  //! compared by identity; the view and the version counter catch the rest.
  struct Stamp {
    c10::Storage storage;
    int64_t offset = 0, version = 0;
    c10::ScalarType dtype = c10::ScalarType::Undefined;
    std::vector<int64_t> sizes, strides;

    explicit Stamp(torch::Tensor const& t)
        : storage(t.storage()),
          offset(t.storage_offset()),
          version(static_cast<int64_t>(t._version())),
          dtype(t.scalar_type()),
          sizes(t.sizes().vec()),
          strides(t.strides().vec()) {}
    bool operator==(Stamp const& o) const {
      return storage.unsafeGetStorageImpl() ==
                 o.storage.unsafeGetStorageImpl() &&
             offset == o.offset && version == o.version && dtype == o.dtype &&
             sizes == o.sizes && strides == o.strides;
    }
  };
  struct Side {
    std::vector<Stamp> grid;          //!< the grid tensors it read
    std::array<int64_t, 3> extent{};  //!< panel, x1 cells, cells along
    PanelRotation::FaceOperands op;
    std::vector<Stamp> area_grid;
    std::array<int64_t, 6> region{};
    torch::Tensor weights;  //!< row-major strip areas for the register's batch
  };
  std::map<int, Side> sides;
  int64_t builds = 0;
};

//! boundary.prescribed: S's mask for R's set_prescribed, per active
//! direction, on every register instance (the hydro's and each Scalar
//! module's). Physical walls prescribe zero flux except for free_rows
//! and the additional rows of each x1 wall.
void supply_prescribed(
    FluxRegister& reg, MeshBlockImpl const* pmb,
    std::vector<int> const& free_rows,
    std::array<std::vector<int>, 2> const& x1_wall_rows = {});

}  // namespace snap
