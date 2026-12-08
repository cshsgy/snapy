#pragma once

// torch
#include <torch/nn/cloneable.h>
#include <torch/nn/module.h>
#include <torch/nn/modules/common.h>

// kintera
#include <kintera/utils/format.hpp>

// arg
#include <snap/add_arg.h>

namespace YAML {
class Node;
}  // namespace YAML

namespace snap {

struct EquationOfStateOptionsImpl;
using EquationOfStateOptions = std::shared_ptr<EquationOfStateOptionsImpl>;

struct SedVelOptionsImpl {
  static std::shared_ptr<SedVelOptionsImpl> create() {
    return std::make_shared<SedVelOptionsImpl>();
  }
  static std::shared_ptr<SedVelOptionsImpl> from_yaml(YAML::Node const& node);

  //! \return species names
  std::vector<std::string> species() const;

  //! id of precipitating particles in kintera's species table
  ADD_ARG(std::vector<int>, particle_ids) = {};

  //! names of precipitating particles, in particle_ids order. Kept from the
  //! card this was parsed from: kintera's species table is process-global and
  //! refills when a later card declares other species (kintera #121), so
  //! particle_ids cannot be resolved through it afterwards (issue #234).
  ADD_ARG(std::vector<std::string>, particle_names) = {};

  //! per particle: radius, density and a constant velocity (0: Stokes)
  ADD_ARG(std::vector<double>, radius) = {};
  ADD_ARG(std::vector<double>, density) = {};
  ADD_ARG(std::vector<double>, const_vsed) = {};

  //! the background gas, H2 by default: molecular diameter [m], Lennard-Jones
  //! energy [J] (59.7 K), molecular mass [kg]; the velocity cap [m/s]
  ADD_ARG(double, a_diameter) = 2.827e-10;
  ADD_ARG(double, a_epsilon_LJ) = 8.24e-22;
  ADD_ARG(double, a_mass) = 3.34e-27;
  ADD_ARG(double, upper_limit) = 5.e3;
};
using SedVelOptions = std::shared_ptr<SedVelOptionsImpl>;

struct SedHydroOptionsImpl {
  static std::shared_ptr<SedHydroOptionsImpl> create() {
    return std::make_shared<SedHydroOptionsImpl>();
  }
  static std::shared_ptr<SedHydroOptionsImpl> from_yaml(
      std::string const& filename);

  //! id of precipitating particles in hydro
  ADD_ARG(std::vector<int>, hydro_ids) = {};

  //! sedimentation/split: keep the settling flux out of the dynamics' x1
  //! flux; the caller applies it with HydroImpl::apply_sedimentation at its
  //! own dt (settling divergence, its face gravity work, the positivity
  //! clamp and the register's "sedimentation" part). Default false: in the
  //! x1 flux, as before
  ADD_ARG(bool, split) = false;

  //! sedimentation/subcycle (m6, opt-in; needs split: true): the library
  //! applies the split settling itself, interleaved with the registered
  //! chemistry step in its slot (the last op of the last RK stage):
  //! n x (apply_sedimentation(u, dt/n); chemistry forward(dt/n)), with n from
  //! chemistry/dt_max (MeshBlockImpl::chemistry_substeps). The ghosts are
  //! refilled once before the first substep. A driver must then not call
  //! apply_sedimentation itself. Default false: the caller applies it
  ADD_ARG(bool, subcycle) = false;

  //! submodules options
  ADD_ARG(EquationOfStateOptions, eos);
  ADD_ARG(SedVelOptions, sedvel);
};
using SedHydroOptions = std::shared_ptr<SedHydroOptionsImpl>;

class FluxRegister;
class HydroImpl;

//! The kernel's tensors in the compute dtype and device, built on first use
//! and again after a move (D8): (nparticle,) and cosine_cell_kj (nc3, nc2);
//! with an embedded boundary also the open fraction of each cell's lower x1
//! face and the cell flags, rebuilt when the installed geometry changes:
//! keyed on the geometry's address and the block's install count, since a
//! replaced geometry can be freed and its address reused
struct SedKernelArgs {
  torch::Tensor radius, density, const_vsed, hydro_ids, cosine_cell_kj;
  torch::Tensor open1, flags;
  void const* geometry = nullptr;
  uint64_t generation = 0;
};

class SedHydroImpl : public torch::nn::Cloneable<SedHydroImpl> {
 public:
  static std::shared_ptr<SedHydroImpl> create(SedHydroOptions const& opts,
                                              torch::nn::Module* p,
                                              std::string const& name = "sed");

  //! the face velocities (cache), the particles' hydro rows, and the x1
  //! settling flux of the stage (P1: EF's buffer, kept until 4.C)
  torch::Tensor vsed, hydro_ids, settling;
  //! particle radius, density, const_vsed (nparticle,), from the options at
  //! reset() (D14: SedVel folded in)
  torch::Tensor radius, density, const_vsed;

  HydroImpl const* phydro = nullptr;  //!< non-owning reference to parent
  SedHydroOptions options;

  SedHydroImpl() : options(SedHydroOptionsImpl::create()) {}
  explicit SedHydroImpl(SedHydroOptions const& options_,
                        torch::nn::Module* p = nullptr);
  void reset() override;

  //! the settling flux of primitives wr added onto out (or zeros)
  torch::Tensor forward(torch::Tensor wr,
                        torch::optional<torch::Tensor> out = torch::nullopt);

  //! the kernel's tensors for `like`'s dtype and device
  SedKernelArgs& kernel_args(torch::Tensor const& like);

  //! whether forward adds anything (gravity and a settling species)
  bool settles() const;

  //! P1: the settling flux into `settling`, then add(1, "sedimentation") of
  //! its rows (species, IVX..IVZ, IPR) onto the register's x1 total
  torch::Tensor const& post(FluxRegister& reg, torch::Tensor wr);

 private:
  SedKernelArgs args_;
};
TORCH_MODULE(SedHydro);

}  // namespace snap

#undef ADD_ARG
