# Horizontal time step, round 2: multirate split-explicit acoustics (draft r2)

Author: Sihe Chen. Base: chengcli/snapy main `47fe5195c4691218aaa9e10e5beb4967a0815a97`.
Brief: Xi, thread 1796671772.593519 (2026-12-07). Reviewers: Linfeng (cost, CUDA,
seams), Jiachen (time integration, integrator fit), Cheng's agent (whole design and
proof plan). r1 is kept as `horizontal-multirate-design-draft-r1.md`; this
revision folds in Cheng's agent's verdict (REQUEST_CHANGES, five blocking
findings, 1796673596) and Xi's host calls (1796673650, 1796673688, 1796673861),
and the measurement of the substep cost (1796673603). Section 10 maps every
finding to its change. Round 1 harness pin for all measurements: cshsgy/snapy
`sihe/lane-b-step0-gate` at `a3d79860e3407631d640402b66ca0d375a3f382d`
(JiachenLiu-Atmos/snapy `0b87f0df` plus the step 0 gate fix, the stage floor
with the clip rule, the per-step record line and the substep probe).

## 0. Summary

Round 1 closed as a no-go: a horizontal IMEX step at mean C 3.54 cost 5.25
control steps (speed-up 0.48) and drove cloud species negative by up to 1.4e-4 of
the row maximum. This design keeps `rk3s4` as the base method and replaces each
of its stage evaluations by a split-explicit stage in the form of Wicker and
Skamarock 2002 and Klemp, Skamarock and Dudhia 2007:

- The slow tendency is the unmodified stage tendency R(Y) of today's code (the
  full WENO5/HLLC flux divergence, the x1 implicit correction, forcing, physics):
  one evaluation per stage, four per step, no split kernel (finding 1).
- Each stage restarts from the step's initial state u0 and integrates the
  horizontal acoustic perturbation from u0 over c_i dt with n_i forward-backward
  substeps, forced by the stage combination of the full tendencies (finding 2,
  fix a). The fast operator is the linearised HLLC flux on piecewise-constant
  perturbations, frozen at u0 once per step.
- Tracers and species are carried once per stage by the substep-averaged mass
  flux through the existing flux-positivity path; the floor and the clip rule of
  commit ab649c1b are applied in the shared stage loop for both arms.

Linear analysis of our operators in the restart form (`docs/notes/stab_restart.py`):
the control's limit is (|u| + c) dt/dx = 1.73; the restart form with exact fast
integration is infinitesimally exact and stable at every big step tested (C up
to 64); with n forward-backward substeps per unit dt (n_i = ceil(n c_i) per
stage) the limit is C_max = 0.83 n at every Mach number, with no advective
plateau up to M C = 3.8; the resolved 48Δx acoustic mode keeps 0.989 of its
amplitude after one period at the ice-giant operating point against 0.9992 for
the control (ratio 0.990), and 0.960 at ρ = 6 on jupiter_gcm. The centred fast
flux of KSD2007 with forward centring does worse in this model (plateau at C =
4.8 and 2.2 for M = 0 and 0.29) because the dissipative part of the acoustic
residual is then left in the slow operator; the HLLC-dissipative fast flux is
the design choice and needs no added damping.

Cost, measured on the L40S (section 7): T_stage = 0.2202 s (one control stage
with the implicit correction), T_once = 0.0016 s (frozen coefficients), T_sub =
0.0048 s (one substep including a three-layer halo exchange, half of it), so
with the control's margin applied to the multirate limit (C_run ≤ 0.81 × 0.83 n):

| deck | M | ρ | n per dt | substeps per step | S | 48Δx amplitude ratio |
|---|---|---|---|---|---|---|
| ice giant (R 4.4) | 0.29 | 4.4 | 8 (11 in 2D) | 24 (33) | 3.87 (3.71) | 0.990 |
| 10 km channel, R 4.2 | 0.31 | 4.2 | 7 | 21 | 3.74 | 0.993 |
| 10 km channel, R 8.3 | 0.14 | 8.3 | 16 | 48 | 6.54 | 0.955 |
| jupiter_gcm, ρ 6 chosen | ≈ 0 | 6 | 13 | 39 | 4.92 | 0.961 |

The six-node exchange per substep is not in these numbers (Linfeng's estimate
enters S as an addition to T_sub). The four GO criteria of section 8 are the
decision; nothing is built until r2 is accepted.

## 1. Literature read for this draft

Unchanged from r1 section 1 (Wicker and Skamarock 2002; Klemp, Skamarock and
Dudhia 2007; Skamarock and Klemp 2007; Sandu 2019 read in full; Baldauf 2010,
Skamarock and Klemp 1992, Skamarock et al. 2012, Knoth and Wensch 2014, Wensch
et al. 2009, Knoth and Wolke 1998 not obtained and not cited for content), with
two additions used below:

- Sandu 2019, section 4: the scalar stability regions are stated for fast
  eigenvalues in a wedge |arg(z_f) − π| ≤ α of the left half plane and are
  smallest at the boundary α = π/2, i.e. for purely imaginary (undamped) fast
  eigenvalues; Sandu's remark that the family suits dispersive fast processes
  that weakly affect the slow dynamics is a statement about that wedge. Our fast
  operator carries the HLLC jump dissipation, so its eigenvalues lie inside the
  wedge (section 3.4); the centred alternative sits on the axis.
- Sandu 2019, page 4: the original MIS method is infinitesimally exact but its
  extensions are not automatically so. The r1 chain form was such an extension
  (finding 2); the restart form of section 3.2 is a MIS with constant forcing
  and is exact by construction.

## 2. The fast/slow split in our finite-volume HLLC scheme (question 1)

### 2.1 What the explicit step does today

`HydroImpl::forward_into` (src/hydro/hydro_forward.cpp) computes one stage
tendency R(Y): (1) primitives; (2) the x1 flux with the well-balanced
reconstruction and HLLC; (3.A) x2/x3 face states by WENO5; (4.A/B) x2/x3 HLLC
fluxes; (5) the flux divergence; (6) forcing; (7) the x1 implicit correction
`_apply_implicit_correction(du, w, dt_corr, dt)` with dt_corr = w2 dt; (8) metric
and Coriolis sources. `MeshBlockImpl::advance_local` combines the stages with the
`rk3s4` weights and applies the conserved limiter after each stage. Nothing in
this list changes: R(Y) is the slow tendency and is evaluated by the unmodified
code.

### 2.2 Which terms are fast

As in r1: the horizontal pressure gradient (the p term of the normal-momentum
flux and the lateral geometric pressure source on the sphere), the horizontal
mass divergence, and in the energy row the divergence of p u_h with the
mass-divergence part of the enthalpy flux. Everything else is slow, including
the vertical direction, which stays in the implicit correction (section 4).

### 2.3 The substep operator, in full-forcing form

Let u0 be the state at the start of the step and L the horizontal acoustic
operator linearised about u0: for a face with averages ρ̄, c̄, h̄ (= c̄²/(γ−1) +
ū²/2 in the frozen form) of u0 on its two sides, and piecewise-constant
perturbations δ on either side,

    F_fast,ρ = ρ̄ (δu_L + δu_R)/2 + (δp_L − δp_R)/(2 c̄)
    F_fast,m = (δp_L + δp_R)/2 + ρ̄ c̄ (δu_L − δu_R)/2
    F_fast,E = h̄ F_fast,ρ + ū (F_fast,m − (δp_L + δp_R)/2)

with δp = c̄² δρ + (γ−1)(δE − ū δm) in the frozen EOS linearisation (the
isentropic direction of round 1, with the energy row carried). This is the
linearised HLLC flux on piecewise-constant data (the rest-state fan of round 1),
and the jump terms are the upwind dissipation of the two acoustic
characteristics. L δ = −div_h F_fast(δ) over the x2 and x3 faces. The
coefficients are computed once per step from u0 (T_once below).

Full-forcing form (finding 1, KSD2007 eq. 13–16): the stage integration is

    v' = Σ_j w_ij R(Y_j) + L (v − Ȳ_i),     Ȳ_i = Σ_j w_ij Y_j,     v(0) = u0,

i.e. the full tendencies of the stage states as a constant forcing plus the fast
operator acting on the perturbation from the forcing state. This is the same
ODE as v' = Σ_j w_ij f_slow(Y_j) + f_fast(v) with f_fast linearised about u0;
written this way no split of the stage flux kernel is needed and the control
code path is untouched. The weights w_ij are the Butcher row of the stage
divided by its abscissa (section 3.2).

Positivity inside the substeps (Cheng's agent, non-blocking): the admissible
condition is ρ(u0) + δρ > 0 and p(u0) + δp > 0 cell by cell, not δρ ≥ 0; the
substep operator is linear and is not floored; the stage-end limiter sees the
summed state (section 5).

### 2.4 Exact reduction to the explicit step

With the substep operator switched off (L ≡ 0, the switch `--substeps 0` of
the harness, which runs the same stage loop, the same fast-coefficient build
and the same accumulation with the fast tendency identically zero, so that it
is not a branch that skips the new code), the stage integration is v = u0 +
c_i dt Σ_j w_ij R(Y_j) = u0 + dt Σ_j a_ij R(Y_j): the `rk3s4` Butcher stage,
with the only difference to today's Shu–Osher evaluation being the order of the
floating-point sums. That is GO criterion (i-a), gated at 1e-13 per row
against unmodified main.

With n = 1 (one forward substep from u0 over c_i dt) the stage is u0 +
c_i dt [Σ_j w_ij R(Y_j) + L(u0 − Ȳ_i)]: `rk3s4` plus the splitting term
c_i dt L(u0 − Ȳ_i), which is O(dt²) per step and vanishes only for the stage
forced by Y_1 = u0. So in the restart form n = 1 is not the explicit step to
round-off; this is the method's own splitting error, and the r1 bit identity
was specific to the r1 chain form, where the perturbation started from the
stage state itself. That is also why the chain was not infinitesimally exact
(finding 2): the two facts are one. Criterion (i-b) checks the splitting term
without gating (section 8).

## 3. Time integration and stability (question 2)

### 3.1 The base scheme is SSPRK(4,3)

pyharp's `rk3s4` (harp/integrator/integrator.cpp) is the Spiteri–Ruuth
SSPRK(4,3): Butcher abscissae c = (0, 1/2, 1, 1/2), A = [[0], [1/2, 0], [1/2,
1/2, 0], [1/6, 1/6, 1/6, 0]], b = (1/6, 1/6, 1/6, 1/2); in Shu–Osher form four
forward-Euler half steps. Linear limit of the control: (|u| + c) dt/dx = 1.73
(section 3.3), of which the production CFL of 1.4 is 81 %.

### 3.2 The multirate scheme: WS2002 restart from u0 (finding 2, fix a)

Each stage i = 2, 3, 4 and the output integrate the fast system from the
step's initial state over c_i dt (and dt for the output):

    v(0) = u0;   v' = Σ_j w_ij R(Y_j) + L (v − Ȳ_i),   Y_i = v(c_i dt),
    w_ij = a_ij / c_i,   and for the output w_j = b_j over dt.

Stage lengths are dt/2, dt, dt/2, dt: 3 dt of fast integration per step, 1.5
times the 2 dt of the r1 chain. With the fast system integrated exactly this is
a multirate infinitesimal method in Sandu's sense (f_slow ≡ 0 gives the exact
fast solution from u0 for every stage), which is what the chain lacked. The
fast integration uses n_i = ceil(n c_i) forward-backward substeps of length
c_i dt / n_i, n being the substep count per unit dt (so 0.5n, n, 0.5n, n per
step, 3n in all):

    momentum forward:        δm ← δm + τ [ −div_h F_fast,m(δ) + Σ w_ij R_m(Y_j) ]
    mass, energy backward:   δρ,E ← δρ,E + τ [ −div_h F_fast,ρE(δ with new δm) + Σ w_ij R_ρE(Y_j) ]

with δ ← v − Ȳ_i carried as the perturbation (δ(0) = u0 − Ȳ_i, which is zero
for the first stage only). The x1 implicit correction is inside R(Y_j), as it is
today (section 4). Order: the base is third order; the split with constant
stage forcing is the Knoth–Wolke/WS2002 construction, whose formal order with
constant forcing is two unless the MIS order conditions hold; WS2002 report
third-order convergence for their RK3 split in practice. I state second order
formally and leave the Wensch-type γ coefficients that would restore third
order as a follow-up for Jiachen's review (section 11, item 1).

Damping: the HLLC jump dissipation in F_fast is the only damping; KSD2007's
forward centring (their eq. 19, p* = p^τ + β_d (p^τ − p^(τ−Δτ)), implemented as
such in the script this time) is available and lowers the limit slightly here
(0.81 n at β_d = 0.1 against 0.83 n), so it is off by default.

### 3.3 Linear stability analysis of the restart form

Model as in r1 (1D linearised acoustic-advection system, dx = 1, time unit
dx/c, M = U/c; control: upwind5 on each characteristic with the Godunov flux;
fast: centred acoustic plus the HLLC jump dissipation on each characteristic;
L_slow = L − L_fast exactly), now in the restart form of 3.2 with three fast
integrators: exact (matrix exponential; the infinitesimal method), n
forward-backward substeps per unit dt, and the n = 1 forward step of (i-b).
Script `docs/notes/stab_restart.py`, output `docs/notes/stab_restart.out` (both
parts: the limits and tables, then the n = 1 order check, the KSD β check and the
margin table); the centred-flux variant is
`docs/notes/stab_restart_centred.py` with `.out`. 121 wavenumbers, spectral
radius ≤ 1 + 1e-9, bracketing and bisection to 0.02 in C.

Control: max c dt/dx = 1.73, 1.52, 1.34 at M = 0, 0.14, 0.29 (1.73 on |u| + c
throughout), as in r1.

Restart form, exact fast integration: stable at every C scanned (to 64) at all
three M, including advective Courant numbers of 9 and 19. The acoustic
dissipation of the fast flux, integrated exactly, controls the high-wavenumber
end; the slow residual is forced through it.

Restart form, forward-backward substeps (C_max = max stable c dt/dx; n per unit
dt; the per-substep Courant number is C_max/n):

| n | M = 0 | M = 0.14 | M = 0.29 |
|---|---|---|---|
| 2 | 1.66 (0.83) | 1.66 (0.83) | 1.66 (0.83) |
| 3 | 2.50 (0.83) | 2.47 (0.82) | 2.45 (0.82) |
| 4 | 3.31 (0.83) | 3.31 (0.83) | 3.31 (0.83) |
| 6 | 4.97 (0.83) | 4.97 (0.83) | 4.97 (0.83) |
| 8 | 6.62 (0.83) | 6.62 (0.83) | 6.62 (0.83) |
| 12 | 9.94 (0.83) | 9.94 (0.83) | 9.94 (0.83) |
| 16 | 13.25 (0.83) | 13.25 (0.83) | 13.25 (0.83) |

The limit is a per-substep acoustic Courant number of 0.83 at every M, with no
advective plateau up to M C = 3.8 (the r1 chain had one at 1.2 to 1.7). The
n = 1 forward-backward row is unstable (C_max 0.06 to 0.08) and is not an
operating point. KSD eq. 19 forward centring at β_d = 0.1: 3.23 (n = 4) and 6.45
(n = 8) at both M = 0 and 0.29, i.e. 0.81 n.

Centred fast flux (KSD2007's choice, no jump dissipation) for comparison:
C_max plateaus at 4.8 (M = 0) and 2.2 (M = 0.29) for every n ≥ 8 and every β_d
in 0 to 0.2, and the same plateaus hold with exact fast integration. The reason
is that the dissipative part of the acoustic residual (upwind5 minus centred)
then sits in the slow operator, which `rk3s4` cannot carry beyond that Courant
number. This is the answer to "which damping": the dissipation belongs in the
fast flux, where the HLLC jump term puts it, and no explicit divergence damping
is needed on top.

n from the stability curve (finding 3): n = ceil(C_run / (0.81 × 0.83)) with
C_run = ρ C_0 the big step's acoustic Courant number, C_0 = 1.4/(1 + M) the
control's, and 0.81 = 1.4/1.73 the control's margin applied to the multirate
limit. In two dimensions (x2 and x3 together) the forward-backward substep
limit on a square cell drops by √2, so n rises by √2 (Cheng's agent's
correction of the r1 factor 2); the numbers of section 7 are 1D and the 2D
count is n_2D = ceil(√2 C_run/(0.81 × 0.83)), 11 instead of 8 on the ice-giant
deck. The cost table carries both.

### 3.4 Accuracy: the 48Δx acoustic mode after one period (criterion iii)

Amplitude of the right-moving 48Δx acoustic eigenmode after one period
(wavelength/(c + U), rounded to whole steps), relative to the exact solution,
from the same script:

| M | control at CFL 1.4 | C = 3 | C = 4 | C = 6 | C = 8.4 | C = 12 | C = 16.8 |
|---|---|---|---|---|---|---|---|
| 0 | 0.9992 (34 steps) | 0.9948 | 0.9908 | 0.9798 | 0.9599 | 0.9271 | 0.8669 |
| 0.29 | 0.9992 (34 steps) | 0.9960 | 0.9926 | 0.9829 | 0.9685 | 0.9352 | 0.9012 |

(exact fast integration; forward-backward with n = 8 or 16 is within 0.001 of
these, n = 4 within 0.013). At the operating points of section 7 the ratio to
the control is 0.990 (ice giant), 0.993 and 0.955 (channel), 0.961 (jupiter_gcm
at ρ = 6); ρ = 12 on jupiter_gcm gives 0.867 and fails (iii). For the record,
Cheng's agent's finding-2 numbers for the r1 chain are reproduced to within 0.04
by `docs/notes/check_chain_exact.py` (the chain with exact fast integration of
each half step from the previous state): 0.685 per step at C 8.4 and 0.375 at
16.8 with the slow part off (theirs 0.723 and 0.341), and 0.150 and 0.040 after
one period at ρ 6 and 12 (theirs 0.162 and 0.047); the restart form gives 0.960
and 0.867 at the same points.

### 3.5 The splitting term at n = 1 (criterion i-b)

In the model, |G_fe1 − G_control| for the 48Δx mode at C_0, C_0/2, C_0/4 is
1.67e-2, 4.19e-3, 1.05e-3 at M = 0 (ratios 4.00, 4.00): O(dt²) per step. Over a
fixed window (one period of the mode, N steps at C and 2N at C/2) the
accumulated difference is 2.97e-2 at C = 0.1 and 1.47e-2 at C = 0.05: ratio
2.0, i.e. first order globally, as Cheng's agent predicted; there is no
leading-order cancellation. The n = 1 forward form is also weakly unstable at
every C (spectral radius 1.0031 at C = 0.1, 1.05 at 0.3, 4.4 at 1.4), so the
(i-b) run is a short window: 20 steps at the control's dt and 40 at dt/2, with
the expected ratio 2 (global) and the per-step ratio 4 as the second check.

## 4. Vertical coupling (question 3)

Unchanged: the x1 implicit correction is part of R(Y_j), applied once per
stage on the stage's explicit increment exactly as today, with dt_corr = w2 dt;
no vertical term inside the substeps. Its cost is in T_stage on both sides of
the budget. The "vertical mass correction" named by Cheng's agent is the x1 mass
flux that the implicit correction moves between cells (the register's total(1)
row, `freg.total(1)`, read by the Coriolis and metric sources and by the scalar
transport); it is unchanged and is accounted once per stage, outside the
substeps. The (x1, x2) linear analysis with the implicit vertical operator is
proof-plan step 3; the Lamb mode of section 3.4 is the horizontal part of it.

## 5. Conservation and positivity (question 4)

Mass and energy: each substep update is the divergence of F_fast at the two
cells of each x2/x3 face; the stage's accumulated fast face flux
(1/n_i) Σ_k F_fast(δ^k) is posted to the flux register beside the slow flux, so
the step is conservative to round-off in flux form, and the panel-seam
reconciliation (`reconcile_panel_seams`) is applied to the accumulated fast
flux as it is to the slow flux (Cheng's agent's seam item; section 6).

Tracer mass flux (named): the mass flux that carries species and passive
scalars in a stage is F_ρ,slow(Y_j) + (1/n_i) Σ_k F_fast,ρ(δ^k), the slow mass
flux of the forcing state plus the substep-averaged fast mass flux, which is
the flux the density row was advanced with (KSD2007's consistency: a constant
mixing ratio is preserved exactly). It enters the existing scalar path and the
`flux_positivity` limiter at the advective CFL, which the big step does not
exceed (section 3.3). Species rows have no fast part.

Floors and clips, one rule in one code path: the conserved limiter runs after
each stage in `advance_local` for both arms. The clip accounting of commit
ab649c1b (cells changed per row, largest change relative to the row maximum,
the 1e-8 hard-clip rule) is today in the harness's ARK path only; r2 moves the
`floor_state` call and its report into the shared stage loop so that n = 0, n = 1
and n > 1 are counted by the same code, which is what "one floor rule for both
arms" requires and round 1's open note asked for. The control's species clips
are then measured for the first time; (iv) reports them.

## 6. Cubed sphere and GPU (question 5)

Halo: one ghost layer of (δρ, δm_2, δm_3, δE) per substep across x2/x3 block
boundaries and panel edges. At a panel edge the perturbation momentum is a
vector and is rotated by the owner-copy seam path of round 1
(`cart_to_face_rows_` on one row); δρ and δE are scalars. After the stage, the
accumulated fast face flux on seam faces is reconciled between the two panels
by `reconcile_panel_seams` exactly as the slow flux is, so that the two sides
see one flux. The substep probe of section 7 used the existing three-layer
interpolating primitive exchange with the panel rotation as an upper bound.

GPU: one coefficient kernel per step (ρ̄, c̄, h̄, ū per face), then per substep
two kernels per direction (momentum forward, mass and energy backward) and the
one-layer exchange. Six-node exchange latency per substep is Linfeng's item
and enters S through T_sub (section 7).

## 7. Cost and go/no-go (question 6)

### 7.1 Measured times (L40S, jupiter_gcm developed checkpoint, six panels in one process, device sync outside the stopwatch, three warm and 30 timed calls; harness pin a3d79860, `--substep-probe true --substeps n`)

| quantity | value | how |
|---|---|---|
| T_stage | 0.2202 s | one control stage `mesh->forward(vars, dt, s)` with the implicit correction, timed in the probe (0.2200 s in the n = 8 run) |
| T_once | 0.0016 s | frozen face coefficients for x2 and x3 (0.0017 s in the n = 8 run) |
| T_sub | 0.0048 s | one forward-backward substep incl. the three-layer halo exchange, of which the exchange is 0.0023 s (n = 8 run: 0.0051 and 0.0027 s) |
| implicit correction | 0.0425 s per stage | control step 1.471 s with it, 1.301 s without (`implicit-scheme` removed), v = 0.13 |

The record run's `control_native_stage` at dt = 1284 s was 0.365 s; the
in-process 0.220 s is used throughout as the conservative denominator.

### 7.2 Speed-up in measured times (finding 4)

Per step the control does four stages; the multirate step does four stages,
four coefficient builds (one per fast integration; one per step if the
coefficients are frozen at u0, which is the design, so T_once counts once but is
kept at four as the conservative bound) and 3n substeps:

    S = 4 ρ T_stage / (4 T_stage + 4 T_once + 3 n T_sub),
    n = ceil( ρ C_0 / (0.81 × 0.83) ),   C_0 = 1.4/(1 + M),   ρ ≤ R.

| deck | M | ρ | n (1D) | S (1D) | n (2D, √2) | S (2D) | 48Δx ratio |
|---|---|---|---|---|---|---|---|
| ice giant, R 4.4 | 0.29 | 4.4 | 8 | 3.87 | 11 | 3.71 | 0.990 |
| 10 km channel, R 4.2 | 0.31 | 4.2 | 7 | 3.74 | 10 | 3.59 | 0.993 |
| 10 km channel, R 8.3 | 0.14 | 8.3 | 16 | 6.54 | 22 | 6.07 | 0.955 |
| jupiter_gcm, ρ 6 chosen | ≈ 0 | 6 | 13 | 4.92 | 18 | 4.61 | 0.961 |

S ≥ 2 on the ice-giant deck needs ρ ≥ 2.3 at n = 8 (Cheng's agent's figure) and
holds up to a per-substep cost of T_sub ≤ 43.8 ms at n = 8 and 31.8 ms at the 2D
count n = 11, 9.1 and 6.6 times the measured 4.8 ms; the six-node exchange would
have to add 27 ms per substep to fail it (`docs/notes/check_chain_exact.py`).

R for jupiter_gcm was measured on the developed checkpoint with the lane B rate
operator: max face-normal wind rate 2.9e-8 s⁻¹ against the sound rate 1.09e-3
s⁻¹, R = 3.7e4; with dx ≈ 2.3e6 m that is a wind of about 0.07 m/s, so this
checkpoint is at rest and tests neither the advective limit nor ρ (finding 5).
It is used for s, T_stage and (i-a)/(i-b) only; (iv) runs on the ice-giant deck.

## 8. GO criteria and proof plan

The four criteria, as ruled by Xi (1796673650, 1796673688, 1796673861), all
required:

(i-a) With the substep operator switched off (`--substeps 0`: the shared stage
loop with the fast operator identically zero, section 2.4), every conservative
row agrees with unmodified main within 1e-13 relative per row over the
30000 s window on jupiter_gcm (the round 1 step 0 metric). This is the gate.
(i-b) Non-gating: at n = 1 the difference to main over 20 steps at the control's
dt and 40 steps at dt/2 drops by about 2 (global first order; per-step ratio 4),
as section 3.5 predicts.

(ii) S ≥ 2 on the ice-giant deck at the margin-matched ρ and its stable n
(section 7.2, 2D count), from measured times, with the six-node exchange per
substep added from Linfeng's estimate.

(iii) In the linear model (`docs/notes/stab_restart.py`, rerun independently by
Cheng's agent), the resolved 48Δx acoustic mode keeps at least 0.9 of the
control's amplitude after one period at that ρ: 0.990 at the ice-giant point
(section 3.4).

(iv) 30000 s stable on the ice-giant deck (not the at-rest jupiter_gcm
checkpoint) at the margin-matched ρ and n, with clips counted by the common
rule of section 5 for both arms and reported as in round 1.

Steps, in order, none started before r2 is accepted: 1. (i-a) and (i-b) on
jupiter_gcm in the harness. 2. (iii) by script, now; Cheng's agent's rerun.
3. The ice-giant deck in the harness: control bracket as in round 1, then the
multirate arm at the margin-matched ρ and n for 30000 s: (iv), with the
per-step record lines and clip counts. 4. S from the measured step times of
step 3 and the six-node exchange estimate: (ii). 5. The (x1, x2) linear
analysis with the implicit vertical operator, and the seam-rotation check on
one rotated panel as in round 1 step 0.

## 9. Harness changes needed (for step 1 onwards; not built yet)

In tools/lane_b on the pin: a `--method multirate --substeps n` arm in
jupiter.cpp that runs the `rk3s4` Butcher stages with the restart integration
of section 3.2, using `mesh->forward` for R(Y_j) unchanged and the substep
operator of the probe (substep.cpp) extended with the energy row's ū terms, the
face areas, the seam reconciliation of the accumulated fast flux, the one-layer
exchange, and the `floor_state` accounting in the shared stage loop. The
`--substeps 0` switch keeps every call and zeroes the fast tendency. Nothing
outside tools/lane_b.

## 10. Findings of the r1 review and what changed

| finding | change in r2 |
|---|---|
| 1 (n = 1 changes the control; R_slow-only forcing) | full-forcing form, section 2.3; no split kernel; step 0 dropped; (i-a) is the gate |
| 2 (chain not infinitesimally exact) | WS2002 restart from u0, section 3.2; exactness shown with the exact fast integrator, section 3.3; criterion (iii), section 3.4 |
| 3 (ice-giant point unstable; n rule; margin) | n from the restart-form curve at the control's margin, section 3.3; the r1 points were unstable in the chain form, which is gone; new table, section 7.2 |
| 4 (s defined inconsistently) | S in measured times with T_stage, T_once, T_sub, section 7 |
| 5 (no pass/fail before measuring; jupiter_gcm at rest) | GO criteria, section 8; (iv) on the ice-giant deck |
| non-blocking: tracer mass flux and vertical mass correction named | sections 5 and 4 |
| ρ + δρ > 0 | section 2.3 |
| shared clip counting | section 5 |
| β per KSD eq. 19 | section 3.2 and the script |
| √2 on n in 2D | sections 3.3 and 7.2 |
| seam vector rotation and flux reconciliation | section 6 |
| Sandu's eigenvalue caveat | section 1 |
| script path and harness pin | `docs/notes/`, pin a3d79860 in the header |

Linfeng's and Jiachen's verdicts on r1: to be folded in here when posted.

## 11. Open points for the reviewers

1. (Jiachen) Formal order of the restart split with constant stage forcing is
   two; the MIS coefficients that restore third order for a four-stage base are
   a follow-up if the order matters at the operating ρ. The accuracy criterion
   (iii) does not depend on it.
2. (Linfeng) The six-node exchange per substep: one ghost layer of four rows,
   3n = 24 times per step on the ice-giant point. The measured single-GPU
   exchange is 2.3 ms with three layers; S ≥ 2 survives up to 25 ms per substep.
3. (Cheng's agent) The chain-form numbers of your check_r1.py are reproduced by
   `stab_restart.py` in exact mode with the chain replaced; the restart-form
   extension for (iii) is the `margin_table` function of the same script.
4. The 2D substep penalty and the (x1, x2) implicit coupling are the two places
   where the 1D model can still be optimistic; both are in the proof plan.
