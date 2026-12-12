#pragma once

// C/C++
#include <cstdint>

// torch
#include <ATen/core/ATen_fwd.h>
#include <ATen/native/DispatchStub.h>

namespace snap {

//! The vertically implicit (m1, p') column update of one fast substep
//! (integration/multirate/vertical; ADI thread 1797051161). Per column of
//! the x1 interior (ni cells, ni + 1 faces, face f the lower face of cell
//! f), backward Euler over tau on the perturbation rows rho', m1, E' of e,
//! linearised about the frozen step state with the fast operator's own law
//! p' = gm1 E', h the frozen enthalpy, c the frozen sound speed:
//!
//!   m1* = m1 + tau g rho'* - tau [A p'*]_lo^hi / V + tau p'* (A_hi - A_lo) / V
//!   E'* = E' - tau [A h_f m*]_lo^hi / V + tau g m1*
//!   rho'* = rho' - tau [A m*]_lo^hi / V
//!
//! with the face states of the linearised Godunov problem (first-order
//! upwind characteristics p' +- c m1):
//!   p'*_f = (p'_L + p'_R) / 2 + c_f (m1_L - m1_R) / 2,
//!   m*_f  = (m1_L + m1_R) / 2 + (p'_L - p'_R) / (2 c_f),
//! walls (the first and last face): m* = 0, p'* = p' -+ c_f m1 of the wall
//! cell (the mirror state). (m1*, E'*) solve a 2 x 2 block-tridiagonal
//! system per column (block Thomas, scratch holds the eliminated blocks);
//! rho'* and the face fluxes (mass m*, momentum p'*, energy h_f m*) follow.
struct FastVerticalArgs {
  double* e;           //!< the x1-interior view of e: cell i, row r at e[r es0 + k es1 + j es2 + i]
  int64_t es0, es1, es2;
  double const* gm1;   //!< [nc3, nc2, ni] frozen gamma - 1
  double const* cf;    //!< [nc3, nc2, ni + 1] frozen face sound speed
  double const* hf;    //!< [nc3, nc2, ni + 1] frozen face enthalpy
  double const* area;  //!< [nc3, nc2, ni + 1] face areas
  double const* vol;   //!< [nc3, nc2, ni] cell volumes
  double* flux;        //!< [3, nc3, nc2, ni + 1] out: mass, momentum, energy face fluxes
  double* scratch;     //!< [nc3, nc2, ni, 6] the eliminated blocks
  int nc3, nc2, ni;
  double tau, grav;
  double const* tau_device;  //!< a captured stage's device dt (null: tau)
  //! diagnostic (ADI thread 1797064501, the corner null test): with
  //! corner_skip >= 0 the columns of the four (ng + corner_skip)^2 corner
  //! squares of the block (the halo's corner block, its edge strips and the
  //! corner_skip x corner_skip interior corner) are left out of the update:
  //! e unchanged, their face fluxes zero; -1 updates every column
  int ng, corner_skip;
};

}  // namespace snap

namespace at::native {

using fast_vertical_fn = void (*)(c10::Device device,
                                  snap::FastVerticalArgs const& args);
DECLARE_DISPATCH(fast_vertical_fn, call_fast_vertical);

}  // namespace at::native
