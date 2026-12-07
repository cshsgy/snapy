#include "seam_register.hpp"

// C/C++
#include <algorithm>
#include <array>
#include <memory>
#include <tuple>
#include <vector>

// snap
#include <snap/snap.h>

#include <snap/coord/coord_rotation.hpp>
#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/hydro/flux_register.hpp>
#include <snap/mesh/exchange_cut.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/mesh/precision_policy.hpp>

#include "cubed_sphere_constants.h"
#include "cubed_sphere_layout.hpp"
#include "exchange.hpp"

namespace snap {

namespace {

//! a panel seam side of the block: the exchange's side, whether the two
//! normals are opposite and whether this block owns the seam
struct PanelSide {
  Exchange::SeamSide ex;
  bool opposite, owner;
};

}  // namespace

static void reconcile_panel_rows(FluxRegister* reg,
                                 std::array<torch::Tensor, 2> const& response,
                                 MeshBlockImpl const* pmb, int tag) {
  auto total = [&](int dim) { return reg ? reg->total(dim) : response[dim - 2]; };
  auto layout = pmb->get_layout();
  if (!layout ||
      dynamic_cast<CubedSphereLayoutImpl const*>(layout.get()) == nullptr)
    return;
  auto c = pmb->pcoord;
  int rank = layout->options->rank();
  auto iloc = layout->loc_of(rank);
  int panel = std::get<2>(iloc);
  int ng = c->options->nghost();
  int is = c->il(), ni = c->iu() + 1 - is;

  Exchange ex(pmb);
  std::vector<PanelSide> sides;
  for (int s = 0; s < 4; ++s) {
    int dim = s < 2 ? 2 : 3;
    if (!total(dim).defined()) continue;
    Exchange::SeamSide side{dim, s};
    if (!ex.resolve_seam(side, false) || layout->panel_of(side.peer) == panel)
      continue;
    side.take = rank > side.peer;  // the lower rank owns the seam
    sides.push_back({side, (s % 2) == (side.peer_side % 2), !side.take});
  }
  if (sides.empty()) return;

  // a side's face plane and its points: [n] along the edge, interior only
  auto along = [&](int s) {
    return s < 2 ? c->ku() - c->kl() + 1 : c->ju() - c->jl() + 1;
  };
  auto plane = [&](int s) {
    return s == SIDE_L   ? c->jl()
           : s == SIDE_R ? c->ju() + 1
           : s == SIDE_B ? c->kl()
                         : c->ku() + 1;
  };
  //! [rows, n, ni] view of a [rows, nc3, nc2, nc1] tensor on side s
  auto strip_index = [&](int s) {
    using at::indexing::Slice;
    std::vector<at::indexing::TensorIndex> ix{Slice(), Slice(ng, ng + along(s)),
                                              Slice(ng, ng + along(s)),
                                              Slice(is, is + ni)};
    ix[s < 2 ? 2 : 1] = plane(s);
    return ix;
  };
  auto slab = [&](torch::Tensor const& t, int s) {
    return t.index(strip_index(s));
  };
  //! the face points (alpha, beta) and face metric cosine, each [n, 1]
  auto points = [&](int s) {
    int n = along(s), p = plane(s);
    if (s < 2)
      return std::make_tuple(
          c->x2f[p], c->x3v.narrow(0, ng, n).view({n, 1}),
          c->cosine_face2_kj.select(1, p).narrow(0, ng, n).view({n, 1}));
    return std::make_tuple(
        c->x2v.narrow(0, ng, n).view({n, 1}), c->x3f[p],
        c->cosine_face3_kj.select(0, p).narrow(0, ng, n).view({n, 1}));
  };
  //! the rows S moves for dim: the total's, then each kept part's (R-4)
  auto rows_of = [&](int dim) {
    std::vector<torch::Tensor> v = {total(dim)};
    if (reg)
      for (auto const& part : reg->kept_parts(dim))
        v.push_back(reg->kept(dim, part));
    return v;
  };
  int nvar = total(sides.front().ex.dim).size(0);
  PanelRotation rot;
  //! every row group's momentum rows as one [3, G, n, ni] view of a
  //! contiguous [G * nvar, n, ni] payload: one rotation call per side
  auto momentum_rows = [&](torch::Tensor const& t) {
    int64_t g = t.size(0) / nvar;
    return t.view({g, nvar, t.size(1), t.size(2)})
        .narrow(1, IVX, 3)
        .transpose(0, 1);
  };
  //! the cached operands with a leading group axis on the cosine (the
  //! raise/lower iterator wants the cosine's rank to match a row's); the
  //! metric broadcasts as it is
  auto grouped = [](PanelRotation::FaceOperands const& op) {
    return PanelRotation::FaceOperands{op.metric, op.cosine.unsqueeze(0)};
  };

  // a side's rotation operands, built once per grid (SeamRotationCache)
  if (!pmb->seam_rotation_cache)
    pmb->seam_rotation_cache = std::make_shared<SeamRotationCache>();
  auto& cache = *pmb->seam_rotation_cache;
  auto operands = [&](int s) -> PanelRotation::FaceOperands const& {
    using Stamp = SeamRotationCache::Stamp;
    std::vector<Stamp> grid =
        s < 2 ? std::vector<Stamp>{Stamp(c->x2f), Stamp(c->x3v),
                                   Stamp(c->cosine_face2_kj)}
              : std::vector<Stamp>{Stamp(c->x2v), Stamp(c->x3f),
                                   Stamp(c->cosine_face3_kj)};
    std::array<int64_t, 3> extent = {panel, ni, along(s)};
    auto& side = cache.sides[s];
    if (side.grid != grid || side.extent != extent) {
      auto [alpha, beta, cosine] = points(s);
      side.op =
          PanelRotation::face_operands({along(s), ni}, alpha, beta, cosine);
      side.grid = std::move(grid);
      side.extent = extent;
      ++cache.builds;
    }
    return side.op;
  };

  // pack: owners' rows, one message per side in Cartesian momentum, into
  // the block's fixed board buffers (V3 B3: a captured segment's graphs
  // write them before the cut and the peer's graphs read them after it);
  // remote receivers use a fixed strip-sized receive buffer
  auto seams = std::make_shared<std::vector<Exchange::SeamSide>>();
  for (auto const& sd : sides) {
    auto s = sd.ex;
    if (sd.owner) {
      std::vector<torch::Tensor> rows;
      for (auto const& t : rows_of(s.dim)) rows.push_back(slab(t, s.side));
      auto payload = torch::cat(rows, 0);
      auto const& op = operands(s.side);
      rot.face_rows_to_cart_(momentum_rows(payload), panel, grouped(op));
      s.send = pmb->board_buffer({tag, s.side, 0}, payload);
      s.send.copy_(payload);
    } else if (!layout->is_local_block(s.peer)) {
      const auto groups = reg ? 1 + static_cast<int64_t>(reg->kept_parts(s.dim).size()) : 1;
      auto shape = std::vector<int64_t>{
          nvar * groups,
          along(s.side), ni};
      auto like = torch::empty(shape, total(s.dim).options());
      s.recv = pmb->board_buffer({tag, s.side, 1}, like);
    }
    seams->push_back(s);
  }

  // the host part, a cut in a captured segment: the owners' buffers posted
  // or sent, the peers' taken or received into the fixed buffers (a local
  // take hands over the owner's fixed buffer, the same tensor at every
  // replay)
  exchange_cut([ex, seams, tag]() { ex.seam_exchange(*seams, tag); });

  // P1: in a capture's warm-up a remote owner's rows did not come
  // (in_capture_rehearsal). The receiver then keeps its own: its rows as
  // their owner would send them, so the unpack below puts them back
  if (in_capture_rehearsal() && !in_segment_capture()) {
    for (size_t k = 0; k < sides.size(); ++k) {
      auto const& sd = sides[k];
      auto const& s = (*seams)[k];
      if (sd.owner || layout->is_local_block(s.peer)) continue;
      std::vector<torch::Tensor> rows;
      for (auto const& t : rows_of(s.dim)) rows.push_back(slab(t, s.side));
      auto own = torch::cat(rows, 0);
      auto const& op = operands(s.side);
      rot.face_rows_to_cart_(momentum_rows(own), panel, grouped(op));
      if (sd.opposite) own = -own;
      if (s.reversed) own = own.flip(1);
      s.recv.copy_(own);
    }
  }

  // unpack: receivers map the owner's rows into this side and replace, per
  // dim
  for (size_t k = 0; k < sides.size(); ++k) {
    auto const& sd = sides[k];
    if (sd.owner) continue;
    auto const& s = (*seams)[k];
    auto g = s.recv;
    if (s.reversed) g = g.flip(1);
    if (sd.opposite)
      g = -g;
    else
      g = g.clone();  // a board hands over the owner's tensor
    auto const& op = operands(s.side);
    rot.cart_to_face_rows_(momentum_rows(g), panel, grouped(op));
    if (!reg) {
      slab(total(s.dim), s.side).copy_(g);
      continue;
    }
    auto ix = strip_index(s.side);
    auto& side = cache.sides[s.side];
    auto wide = PrecisionPolicy::wide(g.device());
    // The batch reuses its weights by tensor identity. Refresh them when the
    // area operands, strip bounds, device or register row count change.
    using Stamp = SeamRotationCache::Stamp;
    std::vector<Stamp> area_grid{Stamp(c->x1v), Stamp(c->dx1f)};
    if (auto* gn = dynamic_cast<GnomonicEquiangleImpl*>(c.get()))
      area_grid.emplace_back(s.dim == 2 ? gn->dx3f_ang_face2_kj
                                        : gn->dx2f_ang_face3_kj);
    auto shape = std::array<int64_t, 3>{nvar, along(s.side), ni};
    std::array<int64_t, 6> region{plane(s.side), ng, along(s.side), is, ni,
                                  nvar};
    if (!side.weights.defined() || side.region != region ||
        side.area_grid != area_grid || side.weights.device() != g.device() ||
        side.weights.scalar_type() != wide) {
      auto area = s.dim == 2 ? c->face_area2() : c->face_area3();
      side.weights = area.unsqueeze(0)
                         .index(ix)
                         .to(g.device(), wide)
                         .expand(shape)
                         .contiguous()
                         .reshape({-1});
      side.area_grid = std::move(area_grid);
      side.region = region;
    }
    reg->replace_panel_strip(s.dim, ix, g, side.weights);
  }
}

void reconcile_panel_seams(FluxRegister& reg, MeshBlockImpl const* pmb,
                           int tag) {
  reconcile_panel_rows(&reg, {}, pmb, tag);
}

void reconcile_panel_response(std::array<torch::Tensor, 2> const& response,
                              MeshBlockImpl const* pmb, int tag) {
  reconcile_panel_rows(nullptr, response, pmb, tag);
}

void supply_prescribed(FluxRegister& reg, MeshBlockImpl const* pmb,
                       std::vector<int> const& free_rows,
                       std::array<std::vector<int>, 2> const& x1_wall_rows) {
  auto c = pmb->pcoord;
  // (dy, dx, dz) of the lower and upper block face of each direction
  std::array<std::array<std::array<int, 3>, 2>, 3> kFace = {
      {{{{0, 0, -1}, {0, 0, 1}}},
       {{{0, -1, 0}, {0, 1, 0}}},
       {{{-1, 0, 0}, {1, 0, 0}}}}};
  std::array<std::array<int, 2>, 3> kPlane = {
      {{c->il(), c->iu() + 1}, {c->jl(), c->ju() + 1}, {c->kl(), c->ku() + 1}}};
  for (int dim = 1; dim <= 3; ++dim) {
    auto t = reg.total(dim);
    if (!t.defined()) continue;
    std::vector<int64_t> planes;
    std::vector<std::vector<int>> rows;  // each plane's free rows
    for (int lu = 0; lu < 2; ++lu) {
      auto o = kFace[dim - 1][lu];
      if (pmb->options->face_kind(o[0], o[1], o[2]) != FaceKind::wall) continue;
      planes.push_back(kPlane[dim - 1][lu]);
      rows.push_back(free_rows);
      if (dim == 1)
        rows.back().insert(rows.back().end(), x1_wall_rows[lu].begin(),
                           x1_wall_rows[lu].end());
    }
    reg.set_prescribed_walls(dim, planes, rows);
  }
}

}  // namespace snap
