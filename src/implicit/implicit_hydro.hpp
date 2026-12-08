#pragma once

// C/C++
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// torch
#include <torch/nn/cloneable.h>
#include <torch/nn/module.h>
#include <torch/nn/modules/common.h>

// snap
#include <snap/forcing/forcing.hpp>
#include <snap/hydro/flux_register.hpp>
#include <snap/hydro/gravity_work.hpp>
#include <snap/utils/step_dt.hpp>

// arg
#include <snap/add_arg.h>

namespace snap {

//! The VIC matrices: the full 5x5 blocks, or the partial 3x3 blocks of rows
//! and columns {rho, m1, E} (implicit-scheme 9 and 1); the value is the size.
enum class VicMatrix : int { partial = 3, full = 5 };

//! implicit-directions: x1 first, then increasing values from {2, 3}
void check_directions(std::vector<int> const& dirs);

struct ImplicitOptionsImpl {
  static std::shared_ptr<ImplicitOptionsImpl> create() {
    return std::make_shared<ImplicitOptionsImpl>();
  }
  static std::shared_ptr<ImplicitOptionsImpl> from_yaml(
      std::string const& filename, bool verbose = false);
  static std::shared_ptr<ImplicitOptionsImpl> from_yaml(const YAML::Node& node);

  ImplicitOptionsImpl() = default;
  //! the VIC matrix: scheme 9 (bit 3 set) is the full one
  VicMatrix matrix() const {
    return (scheme() >> 3) & 1 ? VicMatrix::full : VicMatrix::partial;
  }
  int size() const { return static_cast<int>(matrix()); }

  std::string type() const;
  ADD_ARG(int, scheme) = 0;
  ADD_ARG(std::string, precision) = "auto";
  ADD_ARG(bool, fallback_fp64) = true;
  ADD_ARG(double, advection_cfl) = 1.0;
  ADD_ARG(double, shear_cfl) = 0.0;
  //! the directions (1: x1, 2: x2, 3: x3) the step applies the VIC line
  //! correction along, in order, each once (the ADI sweep); x1 always first.
  //! Default {1}: the vertical correction alone, as before
  ADD_ARG(std::vector<int>, directions) = { 1 };
  //! theta of the horizontal (x2, x3) line corrections: each stage solves
  //! (I + theta w2 dt J) x = du instead of (I + w2 dt J) x = du (w2 the
  //! stage weight, dt_corr in hydro_forward.cpp); 1 is backward Euler,
  //! 0.5 Crank-Nicolson. Default 0.55 (horizontal implicit ruling).
  //! Validated range at 0.55: horizontal acoustic Courant number C <= 4
  //! (Skamarock-Klemp: <= 45 deg phase, >= 0.5 amplitude per buoyancy period
  //! vs explicit RK3 at cfl 0.9). Not enforced: max_time_step bounds the
  //! implicit directions by advection only, so the caller's dt sets C
  ADD_ARG(double, theta) = 0.55;
  //! theta of the vertical (x1) correction; default 1, the correction as
  //! it always was (x1-only decks unchanged bit for bit)
  ADD_ARG(double, theta_x1) = 1.0;
};
using ImplicitOptions = std::shared_ptr<ImplicitOptionsImpl>;

class HydroImpl;

class ImplicitHydroImpl : public torch::nn::Cloneable<ImplicitHydroImpl> {
 public:
  //! Create and register a ImplicitHydro module
  /*!
   * This function registers the created module as a submodule
   * of the given parent module `p`.
   *
   * \param[in] opts      options for creating the `ImplicitHydro` module
   * \param[in] p         parent module for registering the created module
   * \param[in] name      name for the created module
   * \return              created `ImplicitHydro` module
   */
  static std::shared_ptr<ImplicitHydroImpl> create(
      ImplicitOptions const& opts, torch::nn::Module* p,
      std::string const& name = "icorr");

  //! options with which this `ImplicitHydro` was constructed
  ImplicitOptions options;

  //! non-owning pointer to parent
  HydroImpl const* phydro = nullptr;

  //! Constructor to initialize the layer
  ImplicitHydroImpl() : options(ImplicitOptionsImpl::create()) {}
  explicit ImplicitHydroImpl(ImplicitOptions const& options,
                             torch::nn::Module* p = nullptr);
  void reset() override;

  //! corrector for the implicit hydro
  torch::Tensor forward(torch::Tensor du, torch::Tensor w, torch::Tensor gamma,
                        double dt);
  //! V3 I-4: with reg and the step's post_dt (> 0), the face transfers are
  //! posted to reg in phase implicit (add "vic.mass_dry", "vic.mass_species",
  //! "vic.momentum_t"; keep "vic.mass_total"; the amounts "vic.cell",
  //! "vic.mass_clamped" and, full matrix, "vic.momentum_t.top"), each as
  //! M_f / (A_f post_dt), and the gravity-work remainder reads the kept
  //! "vic.mass_total" (I.rst section 4)
  //! V3 I-6: with retry ([nc3, nc2] bool) defined, the predicated FP64
  //! stage: only those columns are solved, every other one is left as it
  //! came in (and posts -0)
  torch::Tensor forward_stage(torch::Tensor du, torch::Tensor w,
                              torch::Tensor gamma, StepDt dt,
                              FluxRegister* reg = nullptr, StepDt post_dt = 0.,
                              torch::Tensor const& retry = {});

  //! The VIC line operator along x_dir (dir 1, 2 or 3): du <- (I + dt
  //! J_dir)^{-1} du on every line of the block along x_dir, the same
  //! block-tridiagonal solve as forward_stage, which it is for dir 1. Applied
  //! once per direction it is the ADI step; applied to a residual (reg null)
  //! it is the line preconditioner of a Newton-Krylov solve. Returns the
  //! correction (du after minus du before), in the global frame. reg, post_dt
  //! and retry as for forward_stage; dir 2 and 3 post their face transfers
  //! to total(dir) (post_line_).
  //!
  //! dir 2 and 3 (Cartesian, no embedded boundary): each line is extracted
  //! with the line axis last and the momenta rotated cyclically, (m_dir,
  //! m_dir+1, m_dir+2) -> (m1, m2, m3), so the x1 kernels (dir 0) solve it
  //! unchanged; the result is rotated and transposed back. Lines are
  //! block-local: a line end at a physical boundary is a wall, as the x1
  //! column's ends are; at a periodic or inter-block face the face flux stays
  //! the explicit (lagged) one, with no implicit increment (its area and
  //! gravity-work weights are zero in the line's operator). The gravity
  //! source Jacobian and face-work rows use the gravity component along the
  //! line (grav2, grav3).
  torch::Tensor apply_direction(int dir, torch::Tensor du, torch::Tensor w,
                                torch::Tensor gamma, StepDt dt,
                                FluxRegister* reg = nullptr,
                                StepDt post_dt = 0.,
                                torch::Tensor const& retry = {});

  //! the check that the lines along dir are whole where they must be: x1
  //! needs both x1 faces physical (nb1 = 1: the vertical solve, its exact
  //! gravity slope and Woodbury wall points have no cross-rank coupling);
  //! x2 and x3 lines are block-local by design and need no such face
  void check_line_extent(int dir) const;

  //! dir 2, 3: whether x_dir is periodic and its block count (nb2, nb3)
  std::pair<bool, int> line_topology(int dir) const;
  //! dir 2, 3, for tests and an NK matrix-vector product: the line blocks
  //! as assembled for (du, w, gamma, dt), du left as it is: {a, b, c,
  //! delta} in the line layout, [1, n_outer, n_inner, n_line * m * m] (Eigen
  //! column-major m x m per cell) and [.., n_line * m] (partial matrix: the
  //! m_t right-hand-side term; full matrix: unset). A periodic line's end
  //! cells couple through b of its first and c of its last cell
  std::vector<torch::Tensor> line_system(int dir, torch::Tensor du,
                                         torch::Tensor w, torch::Tensor gamma,
                                         StepDt dt);
  //! dir 2, 3: the block solution of the last solve, [1, n_outer, n_inner,
  //! n_line * m] in the line frame (rho_total, m_n, [m_t1, m_t2,] E)
  torch::Tensor line_solution(int dir) const;

  //! dir 2, 3: the step status, stage failure (the FP64 stage's predicate,
  //! per line: [n_outer, n_inner] in the line layout), the FP64 merge and
  //! count, as the dir 1 members below do for the x1 columns
  torch::Tensor stage_failed(int dir) const;
  torch::Tensor merge_fp64(int dir, torch::Tensor const& retry);
  void count_fp64_columns(int dir, torch::Tensor const& retry);
  //! a per-line mask ([n_outer, n_inner], the line layout of dir) as a cell
  //! mask [nc3, nc2, nc1] of the global layout
  torch::Tensor line_mask_to_cells(int dir, torch::Tensor const& lines) const;
  //! dir 2, 3: the last correction and the moved masses, global layout
  //! (rows of the mass correction are the line-local slots: IVX requested,
  //! IVY dry, IVZ total face transfer below each cell)
  torch::Tensor correction(int dir) const;
  torch::Tensor mass_correction(int dir) const;

  //! V3 C1: allocates the solve's scratch, the step status and the FP64
  //! stage's predicate for a state of `shape` on `device`, the solve in
  //! `dtype` and, with `retry_dtype`, the FP64 stage's scratch in that dtype,
  //! as the first call would. The stage executor calls it outside a capture,
  //! before its save list, so the warm-up and the capture allocate nothing
  void prepare(torch::Device device, torch::Dtype dtype, at::IntArrayRef shape,
               std::optional<torch::Dtype> retry_dtype = std::nullopt);
  //! V3 C1: the tensors a stage writes and a later one (or the step end)
  //! reads, for the capture's save list: the step status, the FP64 stage's
  //! predicate and the meters
  std::vector<std::pair<std::string, torch::Tensor>> capture_storage() const;

  //! I-6: the columns the last FP32 (or only) stage failed, [nc3, nc2] bool
  //! on the device: the FP64 stage's predicate
  torch::Tensor stage_failed() const { return _stage_failed; }
  //! after the FP64 stage: the FP32 stage's correction where no column was
  //! retried, the FP64 stage's where one was, in the FP32 stage's dtype
  torch::Tensor merge_fp64(torch::Tensor const& retry);
  //! fp64_fallbacks counts the retried columns (I.rst section 10(c))
  void count_fp64_columns(torch::Tensor const& retry);
  torch::Tensor correction() const { return _corr; }
  torch::Tensor mass_correction() const { return _mass_corr; }

  //! running max relative break of the VIC telescoping identity (clamp meter)
  torch::Tensor clamp_residual() const { return _clamp_residual; }

  //! 1 if the dry-gas clamp emptied a cell since the last reset, else 0
  torch::Tensor dry_clamp_step() const { return _dry_clamp_step; }
  void reset_dry_clamp_step() { _dry_clamp_step.zero_(); }

  //! V3 I-5: each column's VicStatusBit [nc3, nc2] (int32), set by the
  //! column's kernel thread and by the result check, kept over the step's
  //! stages until reset_status() (step start)
  torch::Tensor col_status() const;
  //! I-6: whether a column's last solve failed (the FP64 retry failed, or a
  //! failure no FP64 retry followed), OR-reduced, 0-d bool, on the device
  torch::Tensor status() const;
  void reset_status();
  //! on a redo only (the host already synchronised): the failed columns
  void report_failure(std::ostream& os) const;

  //! status() read back: the FP32 fallback's host read (hydro.cpp, until I-6)
  bool solve_failed() const { return status().item<bool>(); }

  //! status() as a 0-d tensor (1 or 0) with `opts`, without a host read: the
  //! redo's slot 5 (meshblock.cpp) until lane X reads retry_flags
  torch::Tensor solve_failed_tensor(torch::TensorOptions const& opts) const {
    return status().to(opts);
  }

 private:
  void ensure_workspace(at::IntArrayRef wshape,
                        torch::TensorOptions const& wopts);
  torch::Tensor _fp64_fallbacks;
  torch::Tensor _status;  // [nc3, nc2] int32: the step's VicStatusBit
  mutable torch::Tensor _status_lut;  // [32] bool: status() per low-bit word
  torch::Tensor _stage_status;  // [nc3, nc2] the stage's, solve dtype (kernel)
  torch::Tensor _stage_failed;  // [nc3, nc2] bool: the FP64 stage's predicate
  //! the FP64 stage's scratch, swapped in for that stage (I-6)
  torch::Tensor _a64, _b64, _c64, _delta64, _du064, _corr64, _mass_corr64,
      _stage_status64;
  void swap_scratch_();

  torch::Tensor _a, _b, _c, _delta, _du0, _corr, _mass_corr, _clamp_residual,
      _dry_clamp_step;

  //! the scratch and status of the x2 (index 0) and x3 (index 1) lines, in
  //! the line layout [nvar, n_outer, n_inner, n_line] (dir 2: k, i, j; dir 3:
  //! j, i, k); undefined until the direction is first used, so an x1-only
  //! block allocates nothing more and reads exactly as before
  struct LineScratch {
    torch::Tensor a, b, c, delta, du0, corr, mass_corr, stage_status;
    torch::Tensor a64, b64, c64, delta64, du064, corr64, mass_corr64,
        stage_status64;
    torch::Tensor status, stage_failed;  // [n_outer, n_inner]: int32, bool
    torch::Tensor corr_global, mass_corr_global;
    void swap();
  };
  std::array<LineScratch, 2> _line;
  bool _assemble_only = false;
  std::vector<torch::Tensor> _line_system;
  void ensure_line_(int dir, LineScratch& L, at::IntArrayRef lshape,
                    torch::TensorOptions const& wopts);
  torch::Tensor forward_line_(int dir, torch::Tensor du, torch::Tensor w,
                              torch::Tensor gamma, StepDt dt, FluxRegister* reg,
                              StepDt post_dt, torch::Tensor const& retry);

  //! the gravity work's grid-only coefficients: W's face weights and the
  //! potentials of the remainder, K's rows and factors (V3 I-3)
  GravityWork _gw;

  //! the post-solve gravity-work remainder, one call (V3 I-3): the work of the
  //! projection and the availability clamp, then the corrected potential
  //! energy's remainder g1 sigma^2 s[du - du0] beyond what the matrix booked;
  //! added to du[IPR] in that order
  void book_remainder_(torch::Tensor du, int wsize, bool radial_exact,
                       double grav1, torch::Tensor const& rx_mass0, int nx1,
                       torch::Tensor const& moved_total);
  //! I-4: the posts, the kept total and the amounts, after the stage's
  //! failure mask
  void post_(FluxRegister& reg, torch::Tensor const& du,
             torch::Tensor const& drop, torch::Tensor const& kdt,
             torch::Tensor const& ptan, torch::Tensor const& energy_solved,
             torch::Tensor const& volume, torch::Tensor const& kept_before,
             torch::Tensor const& eb_flux);
};
TORCH_MODULE(ImplicitHydro);

}  // namespace snap

#undef ADD_ARG
