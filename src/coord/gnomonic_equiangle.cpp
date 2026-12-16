// torch
#include <ATen/TensorIterator.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/csrc/autograd/functions/utils.h>

// snap
#include <snap/snap.h>

#include <snap/eb/geometry.hpp>
#include <snap/eos/equation_of_state.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/layout/cubed_sphere_layout.hpp>
#include <snap/mesh/meshblock.hpp>

#include "coord_dispatch.hpp"
#include "coord_utils.hpp"
#include "cubed_sphere_utils.hpp"
#include "gnomonic_equiangle.hpp"

namespace snap {

//! contravariant components, in the unit (alpha, beta) basis, of the
//! unit-radius rotation field k = z_hat x n at the points (alpha, beta) of
//! face face_id; returns [3, alpha.sizes()...], radial component zero
static torch::Tensor cs_axial_rotation_field(torch::Tensor alpha,
                                             torch::Tensor beta, int face_id) {
  std::vector<int64_t> shape = {3};
  for (auto s : alpha.sizes()) shape.push_back(s);
  // unit position n: the radial unit vector, in Cartesian (z, x, y)
  auto n = torch::zeros(shape, alpha.options());
  n[VEL1].fill_(1.);
  cs_contra_to_cart_(n, alpha, beta, face_id);
  // z_hat x n = (-n_y, n_x, 0) in (x, y, z), ordered (z, x, y) here
  auto k = torch::zeros_like(n);
  k[VEL2] = -n[VEL3];
  k[VEL3] = n[VEL2];
  cs_cart_to_contra_(k, alpha, beta, face_id);
  return k;
}

void GnomonicEquiangleImpl::reset() {
  TORCH_CHECK(pmb, "[GnomonicEquiangle] Parent MeshBlock is null");

  auto const& op = options;
  TORCH_CHECK(op->nx2() == op->nx3(),
              "GnomonicEquiangleImpl::reset(): nx2 must equal nx3");

  TORCH_CHECK(op->interp_order() == 2 || op->interp_order() == 4,
              "GnomonicEquiangle: interp_order must be 2 (linear panel-edge "
              "ghosts) or 4 (cubic)");
  TORCH_CHECK(
      op->interp_order() <= 2 * op->nghost(),
      "Ghost zone size must be at least half of the interpolation order");

  // dimension 1
  auto [df, xv, dv] = x1_metrics_();
  dx1f = register_buffer("dx1f", df);
  x1v = register_buffer("x1v", xv);
  dx1v = register_buffer("dx1v", dv);

  // dimensions 2 and 3 (uniform)
  auto [df2, xv2, dv2] = uniform_axis_metrics_(2);
  dx2f = register_buffer("dx2f", df2);
  x2v = register_buffer("x2v", xv2);
  dx2v = register_buffer("dx2v", dv2);
  auto [df3, xv3, dv3] = uniform_axis_metrics_(3);
  dx3f = register_buffer("dx3f", df3);
  x3v = register_buffer("x3v", xv3);
  dx3v = register_buffer("dx3v", dv3);

  // register buffers defined in the base class
  register_buffer("x1f", x1f);
  x1_moment2_ =
      register_buffer("x1_moment2", radial_face_moment2_(x1f, options->nc1()));
  x1_shift_ = register_buffer("x1_shift",
                              radial_face_centroid_shift_(x1f, options->nc1()));
  register_buffer("x2f", x2f);
  register_buffer("x3f", x3f);

  auto mesh = torch::meshgrid({x3v, x2v}, "ij");
  auto rank = pmb->options->layout()->rank();
  auto face_id = pmb->options->layout()->is_cubed_sphere()
                     ? pmb->get_layout()->panel_of(rank)
                     : 0;
  auto [longitude, latitude] =
      cs_ab_to_lonlat(CS_FACE_NAMES[face_id], mesh[1], mesh[0]);
  register_buffer("longitude", longitude.unsqueeze(-1));
  register_buffer("latitude", latitude.unsqueeze(-1));

  // populate and register geometry data
  auto x = x2v.tan().unsqueeze(0).unsqueeze(-1);
  auto xf = x2f.tan().unsqueeze(0).unsqueeze(-1);
  auto y = x3v.tan().unsqueeze(-1).unsqueeze(-1);
  auto yf = x3f.tan().unsqueeze(-1).unsqueeze(-1);

  auto C = (1.0 + x * x).sqrt();
  auto Cf = (1.0 + xf * xf).sqrt();
  auto D = (1.0 + y * y).sqrt();
  auto Df = (1.0 + yf * yf).sqrt();

  cosine_cell_kj = -x * y / (C * D);
  sine_cell_kj = (1.0 + x * x + y * y).sqrt() / (C * D);

  cosine_face2_kj = -xf * y / (Cf * D);
  sine_face2_kj = (1.0 + xf * xf + y * y).sqrt() / (Cf * D);

  cosine_face3_kj = -x * yf / (C * Df);
  sine_face3_kj = (1.0 + x * x + yf * yf).sqrt() / (C * Df);

  register_buffer("cosine_cell_kj", cosine_cell_kj);
  register_buffer("sine_cell_kj", sine_cell_kj);
  register_buffer("cosine_face2_kj", cosine_face2_kj);
  register_buffer("sine_face2_kj", sine_face2_kj);
  register_buffer("cosine_face3_kj", cosine_face3_kj);
  register_buffer("sine_face3_kj", sine_face3_kj);

  // the angle between the panel points (e, a) and (e, b) (tangents, e held
  // fixed) seen from the centre, written once: a seam face is then the same
  // number on both panels, whichever of x2/x3 is held fixed on each side
  auto arc = [](torch::Tensor const& e, torch::Tensor const& a,
                torch::Tensor const& b) {
    auto e2 = e * e;
    return ((1. + e2 + a * b) /
            ((1. + e2 + a * a).sqrt() * (1. + e2 + b * b).sqrt()))
        .acos();
  };

  auto x1 = x2f.slice(0, 0, op->nc2()).tan().unsqueeze(0).unsqueeze(-1);
  auto x2 = x2f.slice(0, 1, op->nc2() + 1).tan().unsqueeze(0).unsqueeze(-1);

  dx2f_ang_kj = arc(y, x1, x2);
  dx2f_ang_face3_kj = arc(yf, x1, x2);

  register_buffer("dx2f_ang_kj", dx2f_ang_kj);
  register_buffer("dx2f_ang_face3_kj", dx2f_ang_face3_kj);

  auto y1 = x3f.slice(0, 0, op->nc3()).tan().unsqueeze(-1).unsqueeze(-1);
  auto y2 = x3f.slice(0, 1, op->nc3() + 1).tan().unsqueeze(-1).unsqueeze(-1);

  dx3f_ang_kj = arc(x, y1, y2);
  dx3f_ang_face2_kj = arc(xf, y1, y2);

  register_buffer("dx3f_ang_kj", dx3f_ang_kj);
  register_buffer("dx3f_ang_face2_kj", dx3f_ang_face2_kj);

  // exact solid angle of a cell's x1 face: the cube-face rectangle
  // [tan x2f_j, tan x2f_{j+1}] x [tan x3f_k, tan x3f_{k+1}] seen from the
  // centre, the corner sum of atan(x y / sqrt(1 + x^2 + y^2)); the six panels
  // sum to 4 pi
  auto xc = x2f.tan().unsqueeze(0);
  auto yc = x3f.tan().unsqueeze(-1);
  auto corner = (xc * yc / (1. + xc * xc + yc * yc).sqrt()).atan();
  int nc2 = op->nc2(), nc3 = op->nc3();
  solid_angle_kj = (corner.slice(0, 1, nc3 + 1).slice(1, 1, nc2 + 1) -
                    corner.slice(0, 1, nc3 + 1).slice(1, 0, nc2) -
                    corner.slice(0, 0, nc3).slice(1, 1, nc2 + 1) +
                    corner.slice(0, 0, nc3).slice(1, 0, nc2))
                       .unsqueeze(-1);
  register_buffer("solid_angle_kj", solid_angle_kj);

  build_grid_constants();  // the areas and volume, read below

  auto fx = face_area2() * sine_face2_kj;
  auto fy = face_area3() * sine_face3_kj;

  x_ov_rD_kji = (fx.slice(1, 1, op->nc2() + 1) - fx.slice(1, 0, op->nc2())) /
                cell_volume();
  y_ov_rC_kji = (fy.slice(0, 1, op->nc3() + 1) - fy.slice(0, 0, op->nc3())) /
                cell_volume();

  register_buffer("x_ov_rD_kji", x_ov_rD_kji);
  register_buffer("y_ov_rC_kji", y_ov_rC_kji);

  // axial rotation field (see the header; read by lane A's AxialMomentum)
  {
    auto c = torch::meshgrid({x3v, x2v}, "ij");
    aam_k_c = cs_axial_rotation_field(c[1], c[0], face_id).unsqueeze(-1);
    aam_kl_c = aam_k_c.clone();
    coord_vec_lower_(aam_kl_c, cosine_cell_kj);
    aam_kk_c = (aam_k_c * aam_kl_c).sum(0);
    // Exact face averages of the unit-radius field on the x2 and x3 faces.
    // Each such face is a planar sector (the gnomonic plane through the
    // centre) between two corner directions p1, p2 at arc angle dth, so
    //   (1/A) int k dA = [2 sin(dth/2) / dth] k(p_mid),  p_mid = (p1 + p2)/|.|
    // per unit radius; AxialMomentum::flux_form supplies the radial factor.
    // With this average the pressure flux p n A of the four lateral faces
    // sums to p times the exact flux of k through the closed cell, zero.
    auto corner = torch::meshgrid({x3f, x2f}, "ij");
    auto pc = torch::zeros({3, op->nc3() + 1, op->nc2() + 1}, x1v.options());
    pc[VEL1].fill_(1.);
    cs_contra_to_cart_(pc, corner[1], corner[0], face_id);  // unit positions
    // the face mid-direction also gives cos^2(lat) = n_x^2 + n_y^2 there, the
    // planetary AAM per unit mass and radius^2 used by AxialMomentum::rate
    auto face_avg = [&](torch::Tensor p1, torch::Tensor p2, torch::Tensor dth,
                        torch::Tensor alpha, torch::Tensor beta,
                        torch::Tensor& c2) {
      auto pm = p1 + p2;
      pm = pm / pm.square().sum(0, true).sqrt();
      c2 = (pm[VEL2].square() + pm[VEL3].square()).unsqueeze(-1);
      auto k = torch::zeros_like(pm);  // z_hat x p_mid, ordered (z, x, y)
      k[VEL2] = -pm[VEL3];
      k[VEL3] = pm[VEL2];
      cs_cart_to_contra_(k, alpha, beta, face_id);
      auto fac = 2. * (0.5 * dth).sin() / dth;
      return (k * fac.unsqueeze(0)).unsqueeze(-1);
    };
    auto f2 = torch::meshgrid({x3v, x2f}, "ij");
    aam_k_f2 =
        face_avg(pc.slice(1, 0, op->nc3()), pc.slice(1, 1, op->nc3() + 1),
                 dx3f_ang_face2_kj.squeeze(-1), f2[1], f2[0], aam_c2_f2);
    auto f3 = torch::meshgrid({x3f, x2v}, "ij");
    aam_k_f3 =
        face_avg(pc.slice(2, 0, op->nc2()), pc.slice(2, 1, op->nc2() + 1),
                 dx2f_ang_face3_kj.squeeze(-1), f3[1], f3[0], aam_c2_f3);
    register_buffer("aam_k_c", aam_k_c);
    register_buffer("aam_kl_c", aam_kl_c);
    register_buffer("aam_kk_c", aam_kk_c);
    register_buffer("aam_k_f2", aam_k_f2);
    register_buffer("aam_k_f3", aam_k_f3);
    register_buffer("aam_c2_f2", aam_c2_f2);
    register_buffer("aam_c2_f3", aam_c2_f3);
  }

  // register metric data (placeholder, overwritten later)
  auto vol = cell_volume();
  g11 = register_buffer("g11", torch::ones_like(vol));
  g22 = register_buffer("g22", torch::ones_like(vol));
  g33 = register_buffer("g33", torch::ones_like(vol));
  gi11 = register_buffer("gi11", torch::ones_like(vol));
  gi22 = register_buffer("gi22", torch::ones_like(vol));
  gi33 = register_buffer("gi33", torch::ones_like(vol));
  g12 = register_buffer("g12", torch::zeros_like(vol));
  g13 = register_buffer("g13", torch::zeros_like(vol));
  g23 = register_buffer("g23", torch::zeros_like(vol));

  // build global ghost cell usrc
  int N, offset_x, offset_y;
  torch::Tensor usrc;
  N = op->nx2() * pmb->options->layout()->nb(2);
  usrc = torch::empty({op->nghost(), N}, torch::kFloat64);
  cs_build_ghost_usrc(usrc.data_ptr<double>(), N, op->nghost());

  int my_rank = pmb->options->layout()->rank();
  auto [rx, ry, _] = pmb->get_layout()->loc_of(my_rank);
  offset_x = op->nx2() * rx;
  offset_y = op->nx3() * ry;

  // register local ghost cell usrc.
  // The strip these indices address is widened by cs_interp_margin() on each
  // side (see CubedSphereLayout::{serialize,deserialize} and interp_ghost
  // below), so rebase by that -- NOT by interp_order/2, which only ever covered
  // a seam at beta = 0.
  int margin = cs_interp_margin(op->nghost());
  // interp_order 4 does not widen the strip: its 4-point window is clamped
  // inside the received strip (see _interp_ghost)

  // Keep the GLOBAL source coordinate and carry the block's shift as an
  // INTEGER: folding `margin - offset` into the double makes the stored value
  // depend on the decomposition, since `offset` differs per block.
  usrc_BT =
      register_buffer("usrc_BT", usrc.narrow(-1, offset_x, op->nx2()).clone());
  usrc_shift_BT = margin - offset_x;
  usrc_ncell = N;

  usrc_LR = register_buffer(
      "usrc_LR", usrc.narrow(-1, offset_y, op->nx3()).transpose(0, 1).clone());
  usrc_shift_LR = margin - offset_y;

  build_grid_constants();  // again, with usrc
}

// fixed for the grid; called by reset() and after MeshBlock::to (device/dtype)
void GnomonicEquiangleImpl::build_grid_constants() {
  auto put = [&](torch::Tensor& b, std::string const& name, torch::Tensor v) {
    if (named_buffers(false).contains(name))
      b.set_data(v);
    else
      b = register_buffer(name, v);
  };
  auto const& op = options;
  int nc2 = op->nc2(), nc3 = op->nc3();
  // the face areas and cell volume
  put(area1_, "area1", (x1f * x1f).unsqueeze(0).unsqueeze(1) * solid_angle_kj);
  put(area2_, "area2",
      (x1v * dx1f).unsqueeze(0).unsqueeze(1) * dx3f_ang_face2_kj);
  put(area3_, "area3",
      (x1v * dx1f).unsqueeze(0).unsqueeze(1) * dx2f_ang_face3_kj);
  // exact: solid angle times (rp^3 - rm^3) / 3, written as
  // dr (rp^2 + rp rm + rm^2) / 3 so that thin shells do not cancel
  auto rm = x1f.slice(0, 0, op->nc1()), rp = x1f.slice(0, 1, op->nc1() + 1);
  put(volume_, "volume",
      (dx1f * (rp * rp + rp * rm + rm * rm) / 3.0).unsqueeze(0).unsqueeze(1) *
          solid_angle_kj);

  // the x2/x3 face metric and the face rotation scales
  auto cos2 = cosine_face2_kj.narrow(1, 0, nc2);
  auto sin2 = sine_face2_kj.narrow(1, 0, nc2);
  auto cos3 = cosine_face3_kj.narrow(0, 0, nc3);
  auto sin3 = sine_face3_kj.narrow(0, 0, nc3);
  put(ones2_, "ones2", torch::ones_like(cos2));
  put(ones3_, "ones3", torch::ones_like(cos3));
  put(gi2_, "gi2", 1. / (sin2 * sin2));
  put(gi3_, "gi3", 1. / (sin3 * sin3));
  put(sq2_, "sq2", gi2_.sqrt());
  put(rsq2_, "rsq2", 1.0 / gi2_.sqrt());
  put(t32_, "t32", -gi2_.sqrt() * cos2);  // g33 = 1
  put(sq3_, "sq3", gi3_.sqrt());
  put(rsq3_, "rsq3", 1.0 / gi3_.sqrt());
  put(t23_, "t23", -cos3 * gi3_.sqrt());  // g22 = 1

  // the edge interpolation's indices (exact) and weights; usrc comes last
  if (!usrc_LR.defined()) return;
  int margin = cs_interp_margin(op->nghost());
  for (int p = 0; p < 4; ++p) {
    bool lr = p < 2, flip = p % 2;
    auto const& u = lr ? usrc_LR : usrc_BT;
    auto [idx, w] = ghost_plan_(flip ? u : u.flip(lr ? 1 : 0),
                                lr ? usrc_shift_LR : usrc_shift_BT,
                                (lr ? op->nx3() : op->nx2()) + 2 * margin);
    put(ghost_idx_[p], "ghost_idx" + std::to_string(p), idx);
    put(ghost_w_[p], "ghost_w" + std::to_string(p), w);
  }
}

torch::Tensor GnomonicEquiangleImpl::center_width2() const {
  return x1v.unsqueeze(0).unsqueeze(1) * dx2f_ang_kj;
}

torch::Tensor GnomonicEquiangleImpl::center_width3() const {
  return x1v.unsqueeze(0).unsqueeze(1) * dx3f_ang_kj;
}

torch::Tensor GnomonicEquiangleImpl::face_area1() const {
  if (auto eb = pmb->eb_geometry())
    return eb->background_face_area[0] * eb->face_fraction[0];
  return area1_;
}

torch::Tensor GnomonicEquiangleImpl::face_area2() const {
  if (auto eb = pmb->eb_geometry())
    return eb->background_face_area[1] * eb->face_fraction[1];
  return area2_;
}

torch::Tensor GnomonicEquiangleImpl::face_area3() const {
  if (auto eb = pmb->eb_geometry())
    return eb->background_face_area[2] * eb->face_fraction[2];
  return area3_;
}

torch::Tensor GnomonicEquiangleImpl::cell_volume() const {
  if (auto eb = pmb->eb_geometry())
    return eb->background_volume * eb->volume_fraction;
  return volume_;
}

torch::Tensor GnomonicEquiangleImpl::face_moment2_x1() const {
  // face_area2 = (x1v * dx1f) * (angular arc) = 0.5 (rp^2 - rm^2) * arc, and
  // face_area3 likewise: both are the r-weighted radial measure times an
  // angular factor that does not vary along x1 on one face. The angular factor
  // carries the non-orthogonal metric and sqrt(g) and cancels in the average.
  return x1_moment2_;
}

torch::Tensor GnomonicEquiangleImpl::face_centroid_shift_x1() const {
  // Same two geometric measures as spherical-polar: the cell is r^2 dr times
  // an angular factor and an x2/x3 face is r dr times one, so the shift is
  // the same. cell_volume() above is the exact radial integral (rp^3-rm^3)/3
  // times the same solid angle as face_area1().
  return x1_shift_;
}

void GnomonicEquiangleImpl::interp_ghost(
    torch::Tensor var, std::tuple<int, int, int> const& offset) const {
  auto [dy, dx, dz] = offset;
  auto sub = pmb->part(offset, PartOptions().exterior(true).ndim(var.dim()));
  // must match the widening done by CubedSphereLayout::{serialize,deserialize}
  auto margin = cs_interp_margin(options->nghost());

  if (dy != 0 && dx == 0) {
    auto sub1 = pmb->part(
        offset, PartOptions().exterior(true).extend_x2(margin).ndim(var.dim()));
    var.index(sub) = _interp_ghost_BT(var.index(sub1), dy > 0);
  }

  if (dx != 0 && dy == 0) {
    auto sub1 = pmb->part(
        offset, PartOptions().exterior(true).extend_x3(margin).ndim(var.dim()));
    var.index(sub) = _interp_ghost_LR(var.index(sub1), dx > 0);
  }
}

// TODO(cli):: CHECK
void GnomonicEquiangleImpl::_set_face2_metric() const {
  for (auto g : {g11, g22, g33, gi11}) g.set_(ones2_);
  g23.set_(cosine_face2_kj.narrow(1, 0, options->nc2()));
  for (auto g : {gi22, gi33}) g.set_(gi2_);
}

// TODO(cli):: CHECK
void GnomonicEquiangleImpl::_set_face3_metric() const {
  for (auto g : {g11, g22, g33, gi11}) g.set_(ones3_);
  g23.set_(cosine_face3_kj.narrow(0, 0, options->nc3()));
  for (auto g : {gi22, gi33}) g.set_(gi3_);
}

// A radial face uses the cell's angular metric. Keep the projection and its
// inverse in wide registers and round only the two final FP32 components.
static bool rotate_radial_rows(torch::Tensor const& state,
                               torch::Tensor const& cosine,
                               torch::Tensor const& sine, bool inverse) {
  if (!(state.is_cuda() || state.is_cpu()) ||
      state.scalar_type() != torch::kFloat32 ||
      cosine.scalar_type() != torch::kFloat64 ||
      sine.scalar_type() != torch::kFloat64 ||
      torch::autograd::compute_requires_grad(state, cosine, sine))
    return false;
  auto y = state[IVY], z = state[IVZ];
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(false)
                  .add_output(y)
                  .add_output(z)
                  .add_input(cosine)
                  .add_input(sine)
                  .build();
  at::native::call_cs_radial_rotate(state.device().type(), iter, inverse);
  torch::autograd::increment_version(y);
  torch::autograd::increment_version(z);
  return true;
}

void GnomonicEquiangleImpl::prim2local1_(torch::Tensor const& w) const {
  auto cos_theta = cosine_cell_kj;
  auto sin_theta = sine_cell_kj;

  if (rotate_radial_rows(w, cos_theta, sin_theta, false)) return;
  w[IVY] += w[IVZ] * cos_theta;
  w[IVZ] *= sin_theta;
}

// The mixed-precision path keeps the metric in FP64, and rounds the
// contravariant flux components to FP32 before lowering the index.
static void rotate_face_rows(torch::Tensor n, torch::Tensor t,
                             torch::Tensor const& nscale,
                             torch::Tensor const& shear,
                             torch::Tensor const& tscale,
                             torch::Tensor const& cosine = {}) {
  bool gradients =
      torch::GradMode::is_enabled() &&
      (n.requires_grad() || nscale.requires_grad() || shear.requires_grad() ||
       tscale.requires_grad() || (cosine.defined() && cosine.requires_grad()));
  if (!gradients && n.scalar_type() == torch::kFloat32 &&
      nscale.scalar_type() == torch::kFloat64 && (n.is_cpu() || n.is_cuda())) {
    auto iter = at::TensorIteratorConfig()
                    .resize_outputs(false)
                    .check_all_same_dtype(false)
                    .add_output(n)
                    .add_output(t)
                    .add_input(nscale)
                    .add_input(shear)
                    .add_input(tscale)
                    .add_input(cosine.defined() ? cosine : shear)
                    .build();
    // The dispatch stub writes both views directly, bypassing ATen copy_.
    torch::autograd::increment_version(n);
    torch::autograd::increment_version(t);
    at::native::call_cs_face_rotate(n.device().type(), iter, cosine.defined());
    return;
  }
  if (!cosine.defined() && !gradients && n.dtype() == t.dtype() &&
      n.dtype() == shear.dtype() && n.dtype() == nscale.dtype()) {
    t.add_(shear * n);  // in place, t first (it reads the old n)
    n.mul_(nscale);
    return;
  }
  auto tf = (shear * n + t).to(t.scalar_type());  // tscale = 1 on every face
  auto nf = (nscale * n).to(n.scalar_type());
  if (cosine.defined()) {
    n.copy_(nf + tf * cosine);
    t.copy_(tf + nf * cosine);
  } else {
    t.copy_(tf);
    n.copy_(nf);
  }
}

void GnomonicEquiangleImpl::prim2local2_(torch::Tensor const& w) const {
  _set_face2_metric();

  // Extract global projected 4-velocities
  auto uu2 = w[IVY];
  auto uu3 = w[IVZ];

  // Transform projected velocities (T22, T32 = g23 / sqrt(g33), T33 = 1)
  rotate_face_rows(uu2, uu3, rsq2_, g23, ones2_);
}

void GnomonicEquiangleImpl::prim2local3_(torch::Tensor const& w) const {
  _set_face3_metric();

  // Extract global projected 4-velocities
  auto uu2 = w[IVY];
  auto uu3 = w[IVZ];

  // Transform projected velocities (T33, T23 = g23 / sqrt(g22), T22 = 1)
  rotate_face_rows(uu3, uu2, rsq3_, g23, ones3_);
}

// de-orthonormal and transforms to covariant form
void GnomonicEquiangleImpl::flux2global1_(torch::Tensor const& flux) const {
  auto cos_theta = cosine_cell_kj;
  auto sin_theta = sine_cell_kj;

  // Extract contravariant fluxes
  if (rotate_radial_rows(flux, cos_theta, sin_theta, true)) return;
  auto tz = flux[IVZ] / sin_theta;
  auto ty = flux[IVY] - tz * cos_theta;

  // Transform to covariant fluxes
  flux[IVY] = ty + tz * cos_theta;
  flux[IVZ] = tz + ty * cos_theta;
}

// de-orthonormal and transforms to covariant form
void GnomonicEquiangleImpl::flux2global2_(torch::Tensor const& flux) const {
  _set_face2_metric();

  // Extract local conserved quantities and fluxes
  auto txy = flux[IVY];
  auto txz = flux[IVZ];

  rotate_face_rows(txy, txz, sq2_, t32_, ones2_, g23);  // T33 = 1
}

// de-orthonormal and transforms to covariant form
void GnomonicEquiangleImpl::flux2global3_(torch::Tensor const& flux) const {
  _set_face3_metric();

  // Extract local conserved quantities and fluxes
  auto txy = flux[IVY];
  auto txz = flux[IVZ];

  rotate_face_rows(txz, txy, sq3_, t23_, ones3_, g23);  // T22 = 1
}

torch::Tensor GnomonicEquiangleImpl::forward(torch::Tensor prim,
                                             torch::Tensor flux1,
                                             torch::Tensor flux2,
                                             torch::Tensor flux3,
                                             torch::Tensor face_pressure1) {
  return forward_split(prim, flux1, flux2, flux3, face_pressure1, {}, {});
}

torch::Tensor GnomonicEquiangleImpl::forward_split(
    torch::Tensor prim, torch::Tensor flux1, torch::Tensor flux2,
    torch::Tensor flux3, torch::Tensor face_pressure1,
    torch::Tensor const& pressure_base2, torch::Tensor const& pressure_base3) {
  std::string eos_type = pmb->phydro->peos->options->type();
  auto div = CoordinateImpl::forward(prim, flux1, flux2, flux3);

  auto cosine = cosine_cell_kj;
  auto sine2 = sine_cell_kj.square();

  // General variables
  auto v2 = prim[IVY];
  auto v3 = prim[IVZ];
  auto radius = x1v.unsqueeze(0).unsqueeze(1);

  torch::Tensor pr, rho;

  auto v_2 = v2 + v3 * cosine;
  auto v_3 = v3 + v2 * cosine;

  if (eos_type == "shallow-water") {
    pr = 0.5 * prim[IDN].square();
    rho = prim[IDN];
  } else {
    pr = prim[IPR];
    rho = prim[IDN];
    auto src1 = rho * (v2 * v_2 + v3 * v_3) / radius;
    if (face_pressure1.defined()) {
      int si = il();
      int ei = iu() + 1;
      auto pressure_gradient = (face_pressure1.slice(-1, si + 1, ei + 1) -
                                face_pressure1.slice(-1, si, ei)) /
                               dx1f.slice(0, si, ei);
      src1.slice(-1, si, ei) += (CoordinateImpl::face_area1(si + 1, ei + 1) *
                                     face_pressure1.slice(-1, si + 1, ei + 1) -
                                 CoordinateImpl::face_area1(si, ei) *
                                     face_pressure1.slice(-1, si, ei)) /
                                    cell_volume().slice(-1, si, ei) -
                                pressure_gradient;
    } else {
      src1 += 2.0 * pr / radius;
    }
    div[IVX] -= src1;
  }

  // The metric pressure source is p_cell * diff(area*sin(theta))/volume.
  // Combine it with the removed face stress before rounding to flux precision.
  auto lateral = [&](int row, int axis, int start, int stop,
                     torch::Tensor const& base, torch::Tensor const& metric,
                     torch::Tensor const& velocity) {
    auto kinetic = rho * velocity * velocity * sine2;
    if (!base.defined()) {
      div[row] -= metric * (pr + kinetic);
      return;
    }
    auto area_sine =
        axis == 1 ? face_area2() * sine_face2_kj : face_area3() * sine_face3_kj;
    auto cell = pr.slice(axis, start, stop);
    auto stress = [&](int offset) {
      auto f = base.slice(axis, start + offset, stop + offset);
      return area_sine.slice(axis, start + offset, stop + offset) * (f - cell);
    };
    div[row] -= metric * kinetic;
    div[row].slice(axis, start, stop) +=
        (stress(1) - stress(0)) / cell_volume().slice(axis, start, stop);
  };
  lateral(IVY, 1, jl(), ju() + 1, pressure_base2, x_ov_rD_kji, v3);
  lateral(IVZ, 0, kl(), ku() + 1, pressure_base3, y_ov_rC_kji, v2);

  return div;
}

torch::Tensor GnomonicEquiangleImpl::forward_perturbation(
    torch::Tensor prim, torch::Tensor flux1, torch::Tensor flux2,
    torch::Tensor flux3, torch::Tensor const& dp_face1,
    torch::Tensor const& dp_cell) {
  auto div = CoordinateImpl::forward(prim, flux1, flux2, flux3);
  auto const& like = div;
  int si = il(), ei = iu() + 1;
  // FP64 products, then one cast each (L5.4)
  auto sine2 = sine2_cast_.get(
      cached_geometry_(_sine2_cache, [&] { return sine_cell_kj.square(); }),
      like);
  auto a1hi = a1hi_cast_.get(
      cached_geometry_(_a1hi_cache,
                       [&] {
                         return CoordinateImpl::face_area1(si + 1, ei + 1) /
                                cell_volume().slice(-1, si, ei);
                       }),
      like);
  auto a1lo = a1lo_cast_.get(
      cached_geometry_(_a1lo_cache,
                       [&] {
                         return CoordinateImpl::face_area1(si, ei) /
                                cell_volume().slice(-1, si, ei);
                       }),
      like);
  auto cosine = cosine_cell_kj_as(like);
  auto radius = x1v_as(like).unsqueeze(0).unsqueeze(1);
  auto rho = prim[IDN], v2 = prim[IVY], v3 = prim[IVZ];
  auto v_2 = v2 + v3 * cosine, v_3 = v3 + v2 * cosine;
  // radial: centrifugal on totals; the face-form pressure metric on p'*
  auto src1 = rho * (v2 * v_2 + v3 * v_3) / radius;
  auto hi = dp_face1.slice(-1, si + 1, ei + 1), lo = dp_face1.slice(-1, si, ei);
  src1.slice(-1, si, ei) +=
      a1hi * hi - a1lo * lo - (hi - lo) / dx1f_as(like).slice(0, si, ei);
  div[IVX] -= src1;
  // lateral: p'_c and the kinetic metric on totals
  div[IVY] -=
      xov_cast_.get(x_ov_rD_kji, like) * (dp_cell + rho * v3 * v3 * sine2);
  div[IVZ] -=
      yov_cast_.get(y_ov_rC_kji, like) * (dp_cell + rho * v2 * v2 * sine2);
  return div;
}

void GnomonicEquiangleImpl::x1_mass_source_(torch::Tensor du,
                                            torch::Tensor const& prim,
                                            torch::Tensor const& m1,
                                            StepDt dt) const {
  // du[v_i] -= dt m1 v_i / r with the covariant v_2 = v2 + c v3, v_3 = v3 + c
  // v2. (-dt m1 / r) first, as addcmul_(mr, v, -dt) forms (-dt mr) v: the
  // same bits with a host dt, and a device dt (V3 B3) is read on the device
  // the grid in du's dtype (the masters themselves when du is FP64)
  auto c = cosine_cell_kj_as(du);
  auto mdt = (-dt) * (m1 / x1v_as(du).unsqueeze(0).unsqueeze(1));
  du[IVY].addcmul_(mdt, torch::addcmul(prim[IVY], prim[IVZ], c));
  du[IVZ].addcmul_(mdt, torch::addcmul(prim[IVZ], prim[IVY], c));
}

std::pair<torch::Tensor, torch::Tensor> GnomonicEquiangleImpl::ghost_plan_(
    torch::Tensor usrc_t, int shift, int64_t len) const {
  // weight from the GLOBAL coordinate; block shift applied to the integer index
  // only
  auto u0f = usrc_t.floor();
  auto x = usrc_t - u0f;
  auto u0 = u0f.to(torch::kInt64) + shift;

  // geometry/cells/interp_order: 4 replaces the linear rule by 4-point
  // Lagrange along the edge. Window
  // u0-1..u0+2, shifted (one-sided) so that it stays inside the source
  // panel's interior cells [0, N-1] and inside the received strip; the target
  // point is always between u0 and u0+1, so a shifted window still
  // interpolates (never extrapolates) and is still fourth order; only the
  // error constant grows. Next to a cube corner u0 = 0 (or u1 = N-1), so the
  // window there is 0..3 (N-4..N-1). N < 4 falls back to linear. At a block
  // end that is not a cube corner the window can also go one-sided: this
  // happens only from px = 6 on and only in the outermost ghost layer, which
  // does not reach the solution; measured, the results are bitwise equal at
  // px = 1, 4 and 8 (C32) and at px = 1 and 2 (C16, #357). No extra margin is
  // needed since the window never leaves the received strip. Written about
  // node 1 so that a uniform field is returned exactly.
  bool const cubic = options->interp_order() == 4;
  int64_t lo = std::max<int64_t>(0, shift);
  int64_t hi = std::min<int64_t>(len - 1, (int64_t)shift + usrc_ncell - 1);
  if (cubic && hi - lo >= 3) {
    auto s = (u0 - 1).clamp(lo, hi - 3);
    auto t = (u0 - s).to(x.scalar_type()) + x;  // in [0, 3]
    auto c0 = -(t - 1.) * (t - 2.) * (t - 3.) / 6.;
    auto c2 = -t * (t - 1.) * (t - 3.) / 2.;
    auto c3 = t * (t - 1.) * (t - 2.) / 6.;
    return {torch::stack({s, s + 1, s + 2, s + 3}).to(x.scalar_type()),
            torch::stack({c0, c2, c3})};
  }
  // linear, written about buf0 so that equal neighbours give buf0 exactly
  // (interp_order 2, and cubic windows with fewer than 4 source cells)
  return {torch::stack({u0, u0 + 1}).to(x.scalar_type()), x.unsqueeze(0)};
}

torch::Tensor GnomonicEquiangleImpl::_interp_ghost(torch::Tensor buf, int p,
                                                   int dim) const {
  auto const &idx = ghost_idx_[p], &w = ghost_w_[p];
  TORCH_CHECK(buf.size(dim) == (p < 2 ? options->nx3() : options->nx2()) +
                                   2 * cs_interp_margin(options->nghost()),
              "GnomonicEquiangle: unexpected ghost strip length");
  // the plan's [usrc] shape as [1.., usrc, 1], expanded over buf's other dims
  auto vec = idx[0].sizes().vec();
  vec.push_back(1);
  for (int n = 0; n < buf.dim() - 3; n++) vec.insert(vec.begin(), 1);
  auto out = vec;
  out.back() = buf.size(-1);
  for (int n = 0; n < buf.dim() - 3; n++) out[n] = buf.size(n);
  auto b = [&](int k) {
    return buf.gather(dim, idx[k].to(torch::kInt64).view(vec).expand(out));
  };
  auto c = [&](int k) { return w[k].view(vec); };
  if (idx.size(0) == 4) {
    auto b1 = b(1);
    return b1 + c(0) * (b(0) - b1) + c(1) * (b(2) - b1) + c(2) * (b(3) - b1);
  }
  auto buf0 = b(0);
  return buf0 + c(0) * (b(1) - buf0);
}

torch::Tensor GnomonicEquiangleImpl::_interp_ghost_LR(torch::Tensor buf,
                                                      bool flip) const {
  return _interp_ghost(buf, flip ? 1 : 0, -3);
}

torch::Tensor GnomonicEquiangleImpl::_interp_ghost_BT(torch::Tensor buf,
                                                      bool flip) const {
  return _interp_ghost(buf, flip ? 3 : 2, -2);
}

}  // namespace snap
