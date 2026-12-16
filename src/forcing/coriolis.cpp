// yaml
#include <yaml-cpp/yaml.h>

// torch
#include <torch/csrc/autograd/functions/utils.h>

// snap
#include <snap/snap.h>

#include <snap/coord/coord_dispatch.hpp>
#include <snap/coord/coord_utils.hpp>
#include <snap/coord/coordinate.hpp>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/input/check_keys.hpp>
#include <snap/layout/cubed_sphere_layout.hpp>
#include <snap/mesh/meshblock.hpp>

#include "forcing.hpp"

namespace snap {

#include <snap_options/coriolis_read.inc>

CoriolisOptions CoriolisOptionsImpl::from_yaml(YAML::Node const &forcing) {
  return read_forcing(forcing, "coriolis", read_coriolis_rows);
}

CoriolisImpl::CoriolisImpl(CoriolisOptions op, HydroImpl const *p)
    : SourceModule(std::move(op), p) {
  decl_ = {"coriolis", SourcePhase::pre_implicit, false, SourceKind::physical,
           kMomentum,  SourceRegion::interior,    true};
  reset();
}

void CoriolisImpl::reset() {
  TORCH_CHECK(phydro, "[Coriolis] Parent Hydro is null");
  if (options->type() == "123") return;
  auto pcoord = phydro->pmb->pcoord;

  cubed_sphere = false;
  shallow_water = false;
  traditional = false;
  face_id = -1;

  auto mesh = torch::meshgrid({pcoord->x3v, pcoord->x2v, pcoord->x1v}, "ij");

  auto omegaz = options->omega1();
  auto omegax = options->omega2();
  auto omegay = options->omega3();

  if (pcoord->options->type() == "cartesian") {
    omega1 = omegaz * ones_like(mesh[0]);
    omega2 = omegax * ones_like(mesh[0]);
    omega3 = omegay * ones_like(mesh[0]);
  } else if (pcoord->options->type() == "cylindrical") {
    auto theta = mesh[1];

    omega1 = theta.cos() * omegax + theta.sin() * omegay;
    omega2 = -theta.sin() * omegax + theta.cos() * omegay;
    omega3 = omegaz * ones_like(mesh[0]);
  } else if (pcoord->options->type() == "spherical-polar") {
    auto theta = mesh[1];
    auto phi = mesh[0];

    omega1 = theta.sin() * phi.cos() * omegax +
             theta.sin() * phi.sin() * omegay + theta.cos() * omegaz;
    omega2 = theta.cos() * phi.cos() * omegax +
             theta.cos() * phi.sin() * omegay - theta.sin() * omegaz;
    omega3 = -phi.sin() * omegax + phi.cos() * omegay;
  } else if (pcoord->options->type() == "gnomonic-equiangle") {
    int r = phydro->pmb->options->layout()->rank();
    auto layout = phydro->pmb->get_layout();
    auto face = layout->panel_of(r);

    cubed_sphere = true;
    shallow_water = phydro->peos->options->type() == "shallow-water";
    traditional = options->traditional() || shallow_water;
    face_id = face;
    alpha = register_buffer("alpha", mesh[1]);
    beta = register_buffer("beta", mesh[0]);

    auto omega =
        torch::empty({3, mesh[0].size(0), mesh[0].size(1), mesh[0].size(2)},
                     mesh[0].options());
    omega[VEL1].fill_(omegaz);
    omega[VEL2].fill_(omegax);
    omega[VEL3].fill_(omegay);
    cs_cart_to_contra_(omega, alpha, beta, face_id);
    cs_contra_to_sph_(omega, alpha, beta, face_id);

    omega1 = omega[VEL1];
    omega2 = omega[VEL2];
    omega3 = omega[VEL3];

    auto alpha_plane = alpha.narrow(-1, 0, 1);
    auto beta_plane = beta.narrow(-1, 0, 1);
    contra_to_spherical = register_buffer(
        "contra_to_spherical",
        cs_velocity_transform_matrix(alpha_plane, beta_plane, face_id, true));
    spherical_to_covariant = register_buffer(
        "spherical_to_covariant",
        cs_velocity_transform_matrix(alpha_plane, beta_plane, face_id, false,
                                     pcoord->cosine_cell_kj.narrow(-1, 0, 1)));
  } else {
    throw std::runtime_error("Coriolis: unsupported coordinate system");
  }

  register_buffer("omega1", omega1);
  register_buffer("omega2", omega2);
  register_buffer("omega3", omega3);
}

void CoriolisImpl::add(torch::Tensor du, StageState const &s) {
  auto w = s.wc.defined() ? s.wc : s.w;
  auto const &dt = s.dt;
  if (options->type() == "123") {  // the x3 row only in 3D
    if (options->omega1() == 0.0 && options->omega2() == 0.0 &&
        options->omega3() == 0.0)
      return;
    auto twice_dt = dt.scaled(2.);
    auto m1 = w[IDN] * w[IVX];
    auto m2 = w[IDN] * w[IVY];
    auto m3 = w[IDN] * w[IVZ];
    du[IVX] += twice_dt * (options->omega3() * m2 - options->omega2() * m3);
    du[IVY] += twice_dt * (options->omega1() * m3 - options->omega3() * m1);
    if (w.size(1) > 1)
      du[IVZ] += twice_dt * (options->omega2() * m1 - options->omega1() * m2);
    return;
  }
  if (cubed_sphere && traditional && phydro->fp32() &&
      (!phydro->paam || phydro->paam->mode() != AxialMode::exact) &&
      (w.is_cpu() || w.is_cuda()) && w.scalar_type() == torch::kFloat64 &&
      omega1.scalar_type() == w.scalar_type() &&
      contra_to_spherical.scalar_type() == w.scalar_type() &&
      spherical_to_covariant.scalar_type() == w.scalar_type() &&
      !torch::autograd::compute_requires_grad(w, omega1, contra_to_spherical,
                                              spherical_to_covariant)) {
    auto force = torch::empty_like(w.narrow(0, IVY, 2));
    at::TensorIteratorConfig config;
    config.resize_outputs(false).add_owned_output(force[0]).add_owned_output(
        force[1]);
    for (auto row : {IDN, IVX, IVY, IVZ}) config.add_owned_input(w[row]);
    config.add_input(omega1);
    for (int row : {VEL2, VEL3})
      for (int col : {VEL1, VEL2, VEL3})
        config.add_owned_input(contra_to_spherical[row][col]);
    for (int row : {VEL2, VEL3})
      for (int col : {VEL2, VEL3})
        config.add_owned_input(spherical_to_covariant[row][col]);
    auto iter = config.build();
    at::native::call_cs_traditional_force(w.device().type(), iter);
    // Keep the timestep product and source accumulation in the wide dtype.
    du.narrow(0, IVY, 2) += dt * force;
    return;
  }
  if (cubed_sphere) {
    // the masters themselves for an FP64 state; one cast each for the FP32
    // perturbation state (lane 5)
    auto const &c2s = c2s_cast_.get(contra_to_spherical, w);
    auto const &s2c = s2c_cast_.get(spherical_to_covariant, w);
    auto force = w.narrow(0, IVX, 3).clone();
    force *= w[IDN].unsqueeze(0);
    cs_apply_velocity_transform_(force, c2s);

    auto o1 = o1_cast_.get(omega1, w);
    auto o2 = o2_cast_.get(omega2, w);
    auto o3 = o3_cast_.get(omega3, w);
    if (traditional) {
      o2 = torch::zeros_like(omega2);
      o3 = torch::zeros_like(omega3);
    }

    auto m1 = force[VEL1].clone();
    auto m2 = force[VEL2].clone();
    auto m3 = force[VEL3].clone();
    force[VEL1] = 2. * (o3 * m2 - o2 * m3);
    force[VEL2] = 2. * (o1 * m3 - o3 * m1);
    force[VEL3] = 2. * (o2 * m1 - o1 * m2);

    cs_apply_velocity_transform_(force, s2c);
    // conserve-axial-momentum: exact: along the rotation, the flux-form
    // torque of the dissipative x2/x3 mass flux, on top of the cell-form
    // force (pre_implicit only: Hydro arms it once per stage)
    if (phydro->paam) phydro->paam->add_torque(force, w, options->omega1());
    if (traditional) {
      du.narrow(0, IVY, 2) += dt * force.narrow(0, VEL2, 2);
    } else {
      du.narrow(0, IVX, 3) += dt * force;
    }
    return;
  }

  auto twice_dt = dt.scaled(2.);
  auto m1 = w[IDN] * w[IVX];
  auto m2 = w[IDN] * w[IVY];
  auto m3 = w[IDN] * w[IVZ];

  du[IVX] += twice_dt * (omega3 * m2 - omega2 * m3);
  du[IVY] += twice_dt * (omega1 * m3 - omega3 * m1);
  du[IVZ] += twice_dt * (omega2 * m1 - omega1 * m2);
}
}  // namespace snap
