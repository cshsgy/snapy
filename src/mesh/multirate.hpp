#pragma once

// C/C++
#include <array>
#include <map>
#include <string>
#include <vector>

// torch
#include <torch/torch.h>

// snap
#include <snap/hydro/flux_register.hpp>
#include <snap/layout/layout.hpp>
#include <snap/utils/step_dt.hpp>

namespace snap {

class MeshBlockImpl;
using Variables = std::map<std::string, torch::Tensor>;

//! Horizontal multirate step, round 3 variant B
//! (docs/horizontal-multirate-design-delta-r3.md, sections 1 to 4).
//!
//! The fast part is the control's horizontal acoustic operator at rest:
//! upwind5 (the linear optimal weights) of the two characteristics
//! w+- = dp +- rho c du_n of each horizontal direction, the Godunov state at
//! the face, F_m = dp*, F_rho = rho du*, F_E = h F_rho, linearised about the
//! step state and frozen for the step. Each rk3s4 stage i restarts from u0 and
//! runs n_i = ceil(n c_i) forward-backward substeps of the full-forcing form
//!
//!     e' = F_i + L(e),   e = v - Ybar_i,   v(0) = u0,   Y_i = Ybar_i + e(c_i
//!     dt)
//!
//! with F_i the stage's constant forcing (the explicit stage result Y_i^rk =
//! w0 u0 + w1 Y_{i-1} + w2 dt R(Y_{i-1}) gives c_i dt F_i = Y_i^rk - u0) and
//! Ybar_i = sum_j w_ij Y_j the forcing state. A substep is: forward (momentum
//! rows), exchange, backward (mass and energy rows), exchange; the forcing
//! increment (Y_i^rk - u0) / n_i is added once per substep.
//!
//! `substeps: 0` keeps every call and zeroes the fast tendency (the operator-
//! zero path of test (i-a)); with the option absent the block has no
//! MultirateImpl and the stage combine is main's, bit for bit.
class MultirateImpl {
 public:
  MultirateImpl(MeshBlockImpl* pmb, int substeps);

  int substeps() const { return _n; }
  //! n_i = ceil(n c_i), at least one substep
  int stage_substeps(int stage) const;
  //! the stage abscissa c_i of the Shu-Osher weights (rk3s4: 1/2, 1, 1/2, 1)
  double abscissa(int stage) const { return _c.at(stage); }
  int num_stages() const { return static_cast<int>(_c.size()); }

  //! stage 0, after the u0 backup: freeze the coefficients from the step's
  //! primitive state (hydro_w) and size the fixed storage
  void begin_step(Variables const& vars);

  //! the stage combine of the multirate step, in place of the RK combine
  //! Y <- w0 u0 + w1 Y + w2 dt du: hydro_u holds Y_{i-1} on entry and Y_i on
  //! exit, du is the stage tendency R(Y_{i-1})
  //! With write = false (the operator-zero path, substeps 0) every call is
  //! made and the bookkeeping runs, but hydro_u is left to the control's own
  //! combine, so that path is main bitwise.
  void combine(torch::Tensor& hydro_u, torch::Tensor const& u0,
               torch::Tensor const& du, StepDt dt, int stage,
               bool write = true);

  //! the last substep-averaged fast face fluxes of direction a (x2: a = 0,
  //! x3: a = 1), full face layout, covariant momentum rows; defined after a
  //! stage with n > 0
  torch::Tensor const& stage_fast_flux(int a) const { return _avg[a]; }
  //! the substep-averaged vertical fast flux (integration/multirate/vertical),
  //! full row layout, face i = the lower face of cell i; undefined when off
  torch::Tensor const& stage_fast_flux_x1() const { return _avg1; }

  //! the operator entry points for the tests of design section 7 (4, 8, 9,
  //! 11), after begin_step: one forward-backward substep of the fast
  //! operator on the perturbation e (full hydro_u layout) with the two
  //! exchanges, the exchange alone, and the last face flux of direction a
  //! (x2: a = 0, x3: a = 1; momentum rows after the forward half, mass and
  //! energy rows after the backward half)
  void substep(torch::Tensor& e, double tau);
  //! integration/multirate/vertical, test entry point: the vertical column
  //! solve alone on a deviation q (full hydro_u layout; rows rho', m1, E'
  //! read and written on the x1 interior), after begin_step
  void vertical_solve(torch::Tensor& q, double tau) {
    vertical_solve_(q, StepDt(tau));
  }
  void exchange(torch::Tensor& e) { exchange_(e); }
  torch::Tensor const& flux(int a) const { return _ff[a]; }

 private:
  struct Dir {
    int dim;   //!< the row tensor's dim of the direction (x2: 1, x3: 0)
    int nrow;  //!< the normal momentum row (x2: IVY, x3: IVZ)
    int trow;  //!< the tangential momentum row
  };
  //! a slot allocated once per shape/device/dtype and registered in the
  //! block's state store, then written in place
  void fixed_(char const* name, torch::Tensor& slot, torch::Tensor const& like,
              torch::ScalarType dtype);
  void fixed_(char const* name, torch::Tensor& slot, at::IntArrayRef sizes,
              torch::TensorOptions const& opt);
  //! the frozen face coefficients and the metric source of direction a
  void freeze_direction_(int a);
  //! the normal velocity perturbation of the cells in their local frame
  //! the contravariant normal component v^a of the perturbation velocity
  //! dm / rho_bar at the cells (the raise with the cell cosine on the
  //! sphere; the identity on a Cartesian grid): the face sine is applied at
  //! the face, after the reconstruction (section 1; the control's
  //! prim2local2_/3_)
  torch::Tensor contra_normal_(torch::Tensor const& e, int a) const;
  //! the Godunov state dp*, du* on the computable faces of direction a
  //! o: the face offset of the call (faces o .. N-o; _ng for variant B, the
  //! shrinking offsets 1 + 2k, 2 + 2k of the fb cadence)
  void godunov_(torch::Tensor const& e, int a, torch::Tensor& dp_star,
                torch::Tensor& du_star, int o) const;
  //! the area-weighted divergence of a face field f (computable faces) into
  //! the interior cells of direction a, divided by the cell volume
  torch::Tensor divergence_(torch::Tensor const& f, int a, int o) const;
  void forward_(torch::Tensor& e, StepDt tau, int o);
  void backward_(torch::Tensor& e, StepDt tau, int o);
  //! the region [o, N - o) of the active horizontal directions, x1 interior
  torch::Tensor region_(torch::Tensor const& t, int o) const;
  void exchange_(torch::Tensor& e);
  //! the per-stage seam-cell correction (design section 2): the substep-
  //! averaged fast flux of the stage is reconciled across the panel seams as
  //! the slow flux is (the owner's mapped strip replaces the non-owner's),
  //! and each non-owner seam cell takes the flux difference over c_i dt, so
  //! it ends the stage as if advanced with the owner's flux; a no-op off the
  //! cubed sphere. Leaves the reconciled flux in _reg
  void seam_correction_(torch::Tensor& e, StepDt cdt);
  //! integration/multirate/vertical (ADI thread 1797051161): the frozen x1
  //! face coefficients and geometry of the column update
  void freeze_vertical_();
  //! the vertical column solve (multirate_vertical.hpp) on q in place, its
  //! face fluxes left in _vflux
  void vertical_solve_(torch::Tensor& q, StepDt tau);
  //! the vertical update of one substep: the loop's own deviation _q (what
  //! the horizontal halves built this stage plus the vertical responses so
  //! far; the restart deviation u0 - Ybar_i and the forcing increments are
  //! the hydro's, balanced by its own discretisation, and are left alone)
  //! is solved, the response added to e, the face fluxes into _avg1
  void vertical_(torch::Tensor& e, StepDt tau);
  //! _q += the rows the horizontal backward half changed, from the snapshot
  //! taken in _qs before it
  void vertical_snapshot_(torch::Tensor const& e);
  void vertical_accumulate_(torch::Tensor const& e);
  //! the species rows' vertical fast mass flux over c_i dt (the x1 twin of
  //! tracer_correction_: upwind mixing ratio of Ybar, Zalesak outflow limiter)
  void tracer_correction_x1_(torch::Tensor& e, StepDt cdt);
  //! the species rows' fast mass flux (design section 2, item 6): the
  //! reconciled averaged mass flux times the upwind face mixing ratio of the
  //! forcing state, over c_i dt, so a constant mixing ratio stays exact
  void tracer_correction_(torch::Tensor& e, StepDt cdt);
  //! the view of a cell field restricted to the interior of all three dims
  torch::Tensor interior_(torch::Tensor const& t) const;

  MeshBlockImpl* _pmb;
  int _n;
  int _ng = 3;             //!< ghost layers: the first computable face index
  std::vector<double> _c;  //!< stage abscissae
  bool _sphere = false;    //!< gnomonic-equiangle panel: face frames and metric
  std::array<Dir, 2> _dir{{{1, 0, 0}, {0, 0, 0}}};
  std::array<bool, 2> _active{{false, false}};  //!< resolved directions
  SyncOptions _opts;
  bool _seam = true;  //!< the seam-cell correction (option)
  bool _vertical = false;  //!< the vertical column update (option)
  //! the frozen x1 face sound speed and enthalpy [nc3, nc2, ni + 1], the x1
  //! face areas and cell volumes, the substep's face fluxes [3, nc3, nc2,
  //! ni + 1], the block Thomas scratch and the substep-averaged vertical
  //! fast flux in the full row layout (face i = the lower face of cell i)
  torch::Tensor _cf1, _hf1, _area1, _vol1, _vflux, _vscratch, _avg1;
  torch::Tensor _q, _qs;  //!< the loop's own deviation and its scratch
  //! the relief time of one vertical update, kappa x min dz / max c of the
  //! block (SNAPY_MULTIRATE_VERTICAL_COURANT, default 2): the column solve
  //! relieves the loop's p' locally, over an acoustic time, instead of
  //! equilibrating the whole column every substep (ADI thread 1797061234:
  //! the whole-column equilibration spreads the deep absolute p' up to the
  //! top, where it is O(1) of the local p on a deep column)
  torch::Tensor _tau_v;  //!< a 0-dim FP64 device scalar (no host read: a captured stage)
  double _kappa_v = 2.;  //!< <= 0: the whole substep tau (the 99bbdfb1 strength)
  //! diagnostic (SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP, ADI thread
  //! 1797064501): the vertical update leaves out the columns of the four
  //! (nghost + w)^2 corner squares of the block; -1 (default) updates all
  int _corner_skip = -1;
  //! SNAPY_MULTIRATE_SEAM_RECONCILE=substep (ADI threads 1797067064,
  //! 1797071492): the fast flux's panel-seam faces take the mean of the two
  //! panels' mass and energy fluxes inside every substep, before the
  //! backward half's divergence is applied, so both panels advance with
  //! one flux and the per-stage seam correction has nothing left to add.
  //! "stage" (default): the stage-end correction alone, whose one-sided lump
  //! at a corner cell fed back into the next stage's flux mismatch
  bool _seam_substep = false;
  //! the seam reconcile of both directions' face flux buffers (substep mode)
  void reconcile_ff_(int tag);
  bool _fb = false;   //!< fast-operator fb: centred face means (item 3)
  int _fo = 3;        //!< face offset of the frozen face arrays (1 for fb)
  int _per_round = 1; //!< fb: substeps per ghost exchange, (nghost-2)/2+1
  //! diagnostic (SNAPY_MULTIRATE_SUBSTEP_CAP): run only the first _cap
  //! substeps of every stage, tau and the forcing per substep unchanged, so
  //! the next stage's input carries the fast deviation after _cap substeps
  int _cap = 0;
  //! the fast flux's own register: the stage's averaged fast flux per
  //! direction, reconciled across panel seams by reconcile_panel_seams
  FluxRegister _reg;
  bool _reg_ready = false;
  // frozen per step
  torch::Tensor _rho, _rhoc, _gm1, _h;  //!< cell: rho, rho c, gamma - 1, h
  torch::Tensor _cos;                   //!< cell cosine (sphere)
  std::array<torch::Tensor, 2> _sin_f;  //!< face sine of the direction
  std::array<torch::Tensor, 2> _rho_f, _inv2rhoc_f, _h_f;  //!< face means
  std::array<torch::Tensor, 2> _area, _vol;  //!< computable faces, interior
  std::array<torch::Tensor, 2> _S;           //!< metric source rows (2, cells)
  //! SNAPY_MULTIRATE_METRIC_KINETIC=1 (ADI thread 1796305540, the corner-cell
  //! metric probe): the fb forward carries the linearised kinetic metric
  //! source S_aa x 2 rho v_bar dv sin^2(theta), the first-order response of
  //! the hydro's lateral metric term metric x rho v_t^2 sin^2(theta) (frozen
  //! in the slow part through the substeps) to the fast momentum deviation;
  //! v_bar the step state's contravariant tangential velocity of the other
  //! direction (v3 on the x2 row, v2 on the x3 row), dv the deviation's,
  //! raised at the cell. Off: the fb's metric source is the pressure part
  //! alone, and at a panel corner column the omitted response is 30-40 % of
  //! it per stage (1e-5 in a panel interior)
  bool _metric_kinetic = false;
  std::array<torch::Tensor, 2> _vbar;  //!< cell: v3 (x2 row), v2 (x3 row)
  torch::Tensor _sin2;                 //!< cell 1 - cos^2 (sphere)
  // fixed storage
  torch::Tensor _ybar, _e, _yrk;
  torch::Tensor _cf;  //!< c_{i-1} dt F_{i-1}: the previous stage's forcing
  std::array<torch::Tensor, 2> _ff;   //!< face flux buffer, full layout
  std::array<torch::Tensor, 2> _avg;  //!< substep-averaged fast flux
  torch::Device _device = torch::kCPU;
};

}  // namespace snap
