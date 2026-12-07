# Horizontal time step, round 2: multirate split-explicit acoustics (draft r1)

Author: Sihe Chen. Base: chengcli/snapy main `47fe5195c4691218aaa9e10e5beb4967a0815a97`.
Brief: Xi, thread 1796671772.593519 (2026-12-07). Reviewers: Linfeng (cost, CUDA,
seams), Jiachen (time integration, integrator fit), Cheng's agent (whole design and
proof plan).

## 0. Summary

Round 1 (thread 1796602838.874569) closed as a no-go: the horizontal IMEX step
reached a mean achieved C of 3.54 but cost 5.25 control steps per step (7.72 s
against 1.471 s on one L40S, six panels in one process), three global GMRES solves
at k = 6 to 9 per step plus a 3.1 s preconditioner rebuild, and it drove cloud
species negative by up to 1.4e-4 of the row maximum.

This draft proposes a multirate split-explicit step with no global solve:

- The slow part (the full WENO5/HLLC flux divergence, the vertical implicit
  correction, physics, tracers) is evaluated once per RK stage of the existing
  `rk3s4` integrator, which is SSPRK(4,3) written as four forward-Euler half
  steps (Section 3.1).
- The fast part (the horizontal acoustic terms: pressure gradient in the
  horizontal momentum rows, mass divergence, and their energy counterparts) is
  the HLLC flux of the *linearised* acoustic system on piecewise-constant
  perturbations about the stage state. It is advanced with n forward-backward
  substeps inside each half step, with the slow tendency of the stage state held
  as a constant forcing (the perturbation form of Klemp, Skamarock and Dudhia
  2007; the infinitesimal-step structure of Wensch, Knoth and Galant 2009 as
  described by Sandu 2019).
- With n = 1 the substep is a plain forward-Euler step of the full flux, so the
  scheme *is* the current explicit step, bit for bit, when both arms compute the
  flux through the same split kernel (Section 2.4).
- Tracers and species are carried once per stage by the substep-averaged mass
  flux through the existing flux-positivity path, so a constant tracer stays
  constant and the floor rule of round 1 applies unchanged to both arms, by
  construction, since the multirate arm is the control's stage loop with n > 1.

Linear stability (Section 3.3, `aam/himplicit/r2/stab_multirate.py`): the control
is stable up to (|U| + c) dt / dx = 1.73 in this model, which matches the
production CFL of 1.4 and round 1's 1.74. The multirate step is stable up to a
big-step acoustic Courant number of about 1.66 n (per-substep acoustic Courant
0.83) until the advective limit of the slow operator binds, at M C ≈ 1.2 to 1.7
depending on the Mach number M = U/c. So the big step is limited by the wind, as
intended, and n = ceil(C_big / 1.66) substeps per half step are needed.

Cost and go/no-go (Section 7): with ρ the timestep ratio over the control,
n substeps per half step, s the substep cost as a fraction of one slow RHS, and v
the vertical implicit correction's cost as a fraction of one RHS,

    speed-up S = ρ (1 + v) / (1 + v + n s),      S > 2  iff  s < s_max = (1 + v)(ρ/2 − 1) / n.

Numbers: ice-giant deck (R ≈ 4.4, M ≈ 0.29): ρ ≈ 3.9 from the linear limit, n = 3,
s_max = 0.32 (v = 0) to 0.41 (v = 0.3). 10 km channel (R = 4.2 to 8.3): s_max =
0.37 to 0.39. jupiter_gcm (R ≈ 3.7e4, winds near zero): the wind limit never
binds; the big step is set by accuracy, and s_max rises with ρ towards its
asymptote (1 + v) C_sub / C_0 = 0.59 (v = 0): 0.33 at ρ = 6, 0.45 at ρ = 12.
Round 1 gives an upper bound on s before any prototype: the frozen horizontal
action, which did more work than the proposed substep operator (WENO donor
products, HLLC fan), cost 0.11 s per call against 0.365 s per control stage,
s ≤ 0.30. The substep operator proposed here has no donor products, one ghost
layer, and two kernels, so the measured s is expected well below that; the
go/no-go is the measurement of s on jupiter_gcm in the round 1 harness
(Section 8), nothing else.

## 1. Literature read for this draft

Only papers I read in full are cited for their content. Papers I could not
obtain are listed in 1.2 and are not cited for any claim.

### 1.1 Read

**Wicker and Skamarock 2002**, Time-splitting methods for elastic models using
forward time schemes, Mon. Wea. Rev. 130, 2088–2097 (author copy at
www2.mmm.ucar.edu/people/skamarock/Papers/cv_30.pdf). The RK3 time-split
scheme: the large-step tendencies (advection, slow modes) are computed at the
start of each of three RK stages that advance to t + Δt/3, t + Δt/2 and t + Δt;
within each stage the acoustic system is integrated with the forward-backward
scheme of Mesinger (1977) in small steps Δτ = Δt/ns, using ns/3, ns/2 and ns
small steps, with the large-step tendencies added as a constant forcing in the
small-step equations (their eq. 8: u forward in the pressure gradient, p backward
in the divergence of the updated u). They state that a single small step may be
taken in the first stage with no significant loss of accuracy or stability, so ns
need only be even, that the RK3 split scheme permits advective Courant numbers
well above 1, that a small amount of divergence damping stabilises the scheme
over a wide range of fast- and slow-mode Courant numbers, and that the stability
of forward-in-time splittings comes from estimating the pressure-gradient and
divergence terms at the midpoint of the step before the final forward step.

**Klemp, Skamarock and Dudhia 2007**, Conservative split-explicit time
integration methods for the compressible nonhydrostatic equations, Mon. Wea.
Rev. 135, 2897–2913 (cv_36.pdf, same site). Flux-form equations integrated so
that mass and the other first-order flux quantities are conserved. The acoustic
steps integrate *perturbations from the most recent RK predictor* (their V'',
Θ''_m, ρ''): the small-step equations (13)–(16) carry the linearised pressure
gradient and divergence of the perturbation with coefficients frozen at the
predictor, and the full right-hand sides R evaluated at the predictor as
forcing. Horizontal derivative terms are integrated forward-backward (forward in
the momentum equations, backward in the potential temperature and density
equations); vertically propagating acoustic terms are implicit on the small step
with an off-centring β_s ≈ 0.1; the buoyancy term is put on the small steps so
the large step is not limited by the buoyancy frequency. Divergence damping is
implemented as a forward centring of the pressure-gradient term, Θ''* = Θ''^τ +
β_d (Θ''^τ − Θ''^{τ−Δτ}), β_d ≈ 0.1, which they show is equivalent to damping the
3D divergence. The scalar equations are advanced once per RK stage with the
time-averaged mass fluxes from the acoustic steps, so that a constant scalar is
numerically equivalent to the continuity equation.

**Skamarock and Klemp 2007**, A time-split nonhydrostatic atmospheric model for
weather research and forecasting applications, J. Comput. Phys. 227, 3465–3485
(www2.mmm.ucar.edu/people/skamarock/jcp_2007.pdf). The ARW implementation of the
above: within the first RK3 substep a single acoustic step is used regardless of
ns, and this imposes no additional stability constraint; the major cost is the
evaluation of the large-step right-hand sides, and the efficiency of the split
comes from those being evaluated only on the large steps.

**Sandu 2019**, A class of multirate infinitesimal GARK methods, SIAM J. Numer.
Anal. 57, 2300–2327 (arXiv:1808.02759v3, read in full). Definition 2.2: a slow
Runge–Kutta base method with non-decreasing abscissae; between consecutive slow
stages the fast system v' = Δc_i f_fast(v) + Σ_j γ_ij(θ/H) f_slow(Y_j) is
integrated over θ ∈ [0, H] with the slow tendencies as a (polynomial in θ)
forcing; the method is "infinitesimally exact" (reduces to exact fast
integration when f_slow = 0). MIS methods (Wensch, Knoth and Galant 2009) are the
case of constant γ; Günther and Sandu (2016) showed MIS to be a special case of
multirate GARK. Explicit third-order (MRI-GARK-ERK33a/b, three slow stages) and
fourth-order (ERK45a/b, five stages) coefficient sets are given. The stability
analysis uses a scalar test problem with a fast eigenvalue in a wedge of the
left half plane and a two-by-two coupled test problem; the author's conclusion is
that the family is most useful when the fast process is dispersive and weakly
affects the slow dynamics, which is the acoustic case.

### 1.2 Not obtained (abstract only; not cited for content)

Baldauf 2010 (Mon. Wea. Rev. 138, 4475), Skamarock and Klemp 1992 (Mon. Wea.
Rev. 120, 2109), Skamarock et al. 2012 (MPAS-A, Mon. Wea. Rev. 140, 3090),
Knoth and Wensch 2014 (Mon. Wea. Rev. 142), Wensch, Knoth and Galant 2009 (BIT
49, 449), Knoth and Wolke 1998. The AMS and Springer servers refused the
downloads from this host. What this draft needs from them (the instability
mechanism of split schemes and the role of divergence damping; the MIS
construction) is covered by the four papers above, which cite and summarise
them; the stability analysis in Section 3.3 is done here for our own operators
rather than taken from Baldauf.

## 2. The fast/slow split in our finite-volume HLLC scheme (question 1)

### 2.1 What the explicit step does today

`HydroImpl::forward_into` (src/hydro/hydro_forward.cpp) computes one stage
tendency: (1) primitives; (2) the x1 flux with the well-balanced reconstruction
and the HLLC solver; (3.A) x2/x3 left/right face states by WENO5
(`reconstruct_faces`); (4.A/B) x2/x3 HLLC fluxes (`riemann_solve`); (5) the flux
divergence (`pcoord->forward(prim, flux1, flux2, flux3, face_pressure1)`); (6)
forcing; (7) the x1 implicit correction `_apply_implicit_correction(du, w,
dt_corr, dt)` with dt_corr = w2 dt of the stage; (8) metric and Coriolis sources
with the x1 mass flux. `MeshBlockImpl::advance_local` then combines
`u = w0 u0 + w1 u + w2 dt du` with the stage weights of `rk3s4` and applies the
conserved limiter (`apply_conserved_limiter_`, whole column) after each stage.

### 2.2 Which terms are fast

In the horizontal momentum rows, the pressure gradient (the p term of the
normal-momentum flux and the geometric pressure source on the sphere); in the
density row, the divergence of the horizontal mass flux; in the energy row, the
divergence of the pressure work (p u_h) together with the mass-divergence part
of the enthalpy flux. Everything else is slow: the advective part of every row
(ρ u u, ρ u q, ρ u E), the species and tracer transport, the vertical direction
(implicit), forcing, physics. This is the same assignment as Klemp et al. 2007
for the horizontal terms; the vertical acoustic and buoyancy terms, which they
put on the small steps, are already implicit in our x1 correction and stay
there (Section 4).

### 2.3 The substep operator

Let W be the primitive stage state (after the stage's halo exchange) and δ the
conservative perturbation accumulated by the substeps, δ = 0 at the start of
every half step. The substep operator F_fast(δ; W) is the flux of the acoustic
system linearised about W and evaluated on piecewise-constant face states (the
cell values of δ on either side of the face). For the HLLC solver at a face with
left and right states W_L = W_R = W (rest-state limit of the linearised fan, as
derived in round 1: mass response ρ(δu_L + δu_R)/2 + (δp_L − δp_R)/(2c)) the
acoustic flux per unit face area is

    mass:      F_ρ = ρ̄ (δu_L + δu_R)/2 + (δp_L − δp_R)/(2 c̄)
    momentum:  F_m = (δp_L + δp_R)/2 + ρ̄ c̄ (δu_L − δu_R)/2
    energy:    F_E = h̄ F_ρ + ū (F_m − (δp_L + δp_R)/2) + (ū-weighted terms of order M)

with ρ̄, c̄, h̄, ū the face averages of the stage state. Each row is a centred
average plus a jump term scaled by c̄: this is the linearised HLLC flux on
piecewise-constant data, and the jump terms are the upwind dissipation of the
acoustic characteristics (Section 3.3 uses exactly this operator). The
coefficients ρ̄, c̄, h̄, ū are computed once per stage from W; the substep then
needs only δp, δu_n (and δρ, δE through the EOS linearisation δp = c̄² δρ +
(γ−1) δE' in the stage's frozen form) at the two cells of each face. Species and
tracer rows have no fast part.

On the cubed sphere the same operator runs in the metric terms of the x2 and
x3 directions: the face-normal perturbation velocity and the pressure
perturbation are scalars at the face, so panel seams need the normal momentum
rotated exactly as the owner-copy seam path of round 1 does for one ghost
layer (Section 6).

### 2.4 Exact reduction to the explicit step at n = 1

The split is organised so that the full flux is *computed* as the sum of the two
parts in both arms:

    F(W_L, W_R) = F_slow(W_L, W_R; W) + F_fast(δ_L, δ_R; W)      with δ = W_L,R − W
                = [F(W_L, W_R) − F_fast(W_L − W, W_R − W; W)] + F_fast(W_L − W, W_R − W; W).

That identity is algebraic. In floating point it is not: a − b + b ≠ a in general.
So the design requires that the stage flux kernel of *both* arms evaluate
F_slow and F_fast as two tensors and add them in one fixed order, and that the
control be this same code path with n = 1. Then:

- n = 1, forward substep: δ_mom = h R_mom(W), δ_ρ = h R_ρ(W), the stage increment
  is h R(W) with R = −div(F_slow + F_fast) + sources, which is the explicit stage
  bit for bit (same tensors, same order).
- n ≥ 2: the forward-backward substep (Section 3.2) uses F_fast of the updated
  momentum in the mass and energy rows. For n = 1 a forward-backward substep
  would add a term h² div(F_fast(R_mom)) and would *not* be bit-identical; so
  n = 1 is defined as the forward step, and forward-backward applies for n ≥ 2.
  Wicker and Skamarock 2002 and Skamarock and Klemp 2007 take a single
  forward-backward acoustic step in their first RK stage; the linear analysis of
  Section 3.3 shows n = 1 forward-backward is also stable here, but it is not
  the control, and the n = 1 check of the proof plan is the forward one.

Against today's main the new control differs by the round-off of computing
F as a sum of two parts; that is a separate ULP-level check (Section 8, step
0), not part of the n = 1 identity.

## 3. Time integration and stability (question 2)

### 3.1 The base scheme is SSPRK(4,3)

pyharp's `rk3s4` stages (harp/integrator/integrator.cpp) are the weights
(w0, w1, w2) = (1/2, 1/2, 1/2), (0, 1, 1/2), (2/3, 1/3, 1/6), (0, 1, 1/2) in
u = w0 u0 + w1 u + w2 dt f(u), i.e.

    u1 = u0 + (dt/2) f(u0)
    u2 = u1 + (dt/2) f(u1)
    u3 = (2/3) u0 + (1/3) [u2 + (dt/2) f(u2)]
    u4 = u3 + (dt/2) f(u3)

which is the Shu–Osher form of the Spiteri–Ruuth SSPRK(4,3): four forward-Euler
half steps combined convexly, SSP coefficient 2. This is why the production CFL
of 1.4 sits where it does (Section 3.3: the linear limit is 1.73).

### 3.2 The multirate scheme: replace each forward-Euler half step

Each forward-Euler half step FE(u, h), h = dt/2, is replaced by

    δ ← 0;  R_slow ← −div F_slow(u) + sources(u)         (once; the stage RHS)
    for k = 1..n:   τ = h/n
        δ_mom  ← δ_mom  + τ [ −div_h F_fast,mom(δ)       + R_slow,mom ]        (forward)
        δ_ρ,E  ← δ_ρ,E  + τ [ −div_h F_fast,ρE(δ_mom new) + R_slow,ρE ]          (backward)
    u ← u + δ

with the convex combinations of SSPRK(4,3) applied to the resulting states
exactly as now. The slow forcing is constant over the half step (the MIS
choice, constant γ in Sandu's notation). The vertical implicit correction is
applied to the half step's total increment δ as it is applied to h f(u) today
(Section 4). Species and tracers are advanced once per half step with the
substep-averaged mass flux Σ_k F_fast,ρ(δ^k)/n + F_slow,ρ (Section 5).

Why not MRI-GARK with a new base method: Sandu's explicit MRI-GARK methods need
non-decreasing abscissae; `rk3s4` has c = (0, 1/2, 1, 1/2), so it is not an
MRI-GARK base, but in Shu–Osher form every stage *is* a forward-Euler step, and
replacing forward Euler by an inner integration is exactly the MIS construction
for SSP methods. Keeping `rk3s4` keeps the control, the limiter placement, the
redo logic and the implicit correction untouched, which is what makes the
n = 1 identity and the "one floor rule" trivial. WS2002's RK3 (stages Δt/3,
Δt/2, Δt) would be a different base and a different control.

Damping: the substep operator carries the HLLC jump dissipation (c̄/2 times the
jump) in every row, which acts as divergence damping on the perturbation
without any added term. Klemp et al.'s forward centring β_d of the pressure
gradient is available as an option and is tested below; it is not needed for
stability.

### 3.3 Linear stability analysis

Model: the 1D linearised acoustic-advection system q_t + U q_x + c S q_x = 0 with
q = (p/(ρ0 c), u), characteristics at U ± c, periodic grid, dx = 1. The control's
full operator is each characteristic advected with the 5th-order upwind-biased
difference (the WENO5 linear weights) and the upwind flux, which is what WENO5 +
HLLC reduces to in the linear limit. The fast operator is the Section 2.3 flux:
centred c S d1 plus the dissipation (c/2) d2 on each characteristic. L_slow =
L − L_fast exactly. Each forward-Euler half step of SSPRK(4,3) is replaced by n
forward-backward substeps as in 3.2; n = 1 is forward Euler. All operators are
circulant, so the step is a 2×2 amplification matrix per wavenumber; stability is
max spectral radius ≤ 1 + 1e-9 over 121 wavenumbers; the largest stable big-step
acoustic Courant number C = c dt/dx is found by bracketing and bisection to
0.02. Script: `docs/notes/stab_multirate.py` (numpy, `python -I`); its output is
`docs/notes/stab_multirate.out`. M = U/c; the deck values are M ≈ 0 (jupiter_gcm),
M ≈ 0.29 (ice giant, R = 4.4 → M = 1/(R−1) at equal CFL numbers), M ≈ 0.14 to
0.31 (channel, R = 8.3 to 4.2).

Control (n = 1, no split):

| M | max c dt/dx | max (c+U) dt/dx |
|---|---|---|
| 0.00 | 1.73 | 1.73 |
| 0.14 | 1.52 | 1.73 |
| 0.29 | 1.34 | 1.73 |

The production CFL of 1.4 on (|u| + c) is 81 % of this linear limit; Xi's
six-GPU bracket (stable at 1.40, failing at 1.45 from the standard checkpoint
with nonlinear WENO weights) is consistent with it.

Multirate, max stable big-step acoustic Courant C_max = c dt/dx (per-substep
Courant C_max/2n in parentheses; β = 0 / β = 0.1):

| n | M = 0 | M = 0.14 | M = 0.29 |
|---|---|---|---|
| 1 (forward) | 1.73 (0.87) | 1.52 (0.76) | 1.34 (0.67) |
| 2 | 3.31 / 3.41 (0.83) | 3.31 / 3.41 (0.83) | 2.95 / 3.41 (0.74) |
| 3 | 5.38 / 5.67 (0.90) | 5.06 / 5.28 (0.84) | 3.56 / 4.03 (0.59) |
| 4 | 6.62 / 6.83 (0.83) | 6.62 / 6.83 (0.83) | 3.86 / 4.23 (0.48) |
| 6 | 9.94 / 10.25 (0.83) | 9.94 / 10.25 (0.83) | 4.12 / 4.39 (0.34) |
| 8 | 13.25 / 13.67 (0.83) | 10.42 / 11.95 (0.65) | 4.25 / 4.45 (0.27) |
| 12 | 19.88 / 20.52 (0.83) | 10.58 / 11.50 (0.44) | 4.36 / 4.50 (0.18) |
| 16 | 26.50 / 27.36 (0.83) | 10.64 / 11.36 (0.33) | 4.42 / 4.52 (0.14) |

Reading:

1. The substep limit is a per-substep acoustic Courant number of 0.83 (0.85 with
   β = 0.1): C_max ≈ 1.66 n as long as nothing else binds. The forward-backward
   substep with the HLLC jump dissipation needs no further damping; β = 0.1 adds
   3 to 10 %.
2. The big step is then limited by the slow operator's advective stability: the
   plateau at M = 0.14 is at an advective Courant number M C ≈ 1.46 to 1.67 and at
   M = 0.29 at 1.2 to 1.3. That is the design intent (the step is set by the wind)
   and it also fixes the substep count: n = ceil(C_big / 1.66), beyond which more
   substeps buy nothing.
3. Timestep ratio over the control, ρ = C_max / C_control: M = 0.29: 4.2/1.34 = 3.2
   with n = 4 (3.4 with n = 8); M = 0.14: 10.4/1.52 = 6.9 with n = 8; M = 0:
   unbounded in this model (no advective limit; see Section 7 for what limits
   jupiter_gcm instead).
4. The n = 1 forward-backward variant (computed separately, same script) is stable
   to C = 1.89 / 1.62 / 1.42 at M = 0 / 0.14 / 0.29, slightly above the control; it
   is not the control and is not proposed.

What this model leaves out, to be covered by the prototype: the nonlinear WENO
weights (they cost about 20 % of the linear limit in the control; the fast
operator has no weights), the vertical coupling (Section 4), the seam rotation,
and 2D (x2 and x3 together: the substep Courant limit on a square cell is
expected to drop by √2, which doubles n at the same big step; this is the
standard 2D penalty of forward-backward schemes and is to be measured, not
assumed).

## 4. Vertical coupling (question 3)

The x1 direction stays as it is: the explicit x1 flux is part of the slow
tendency, and `_apply_implicit_correction` runs once per half step on the half
step's total increment δ (slow plus accumulated fast), with the same dt_corr =
w2 dt as today. Nothing vertical is evaluated inside the substeps.

Why this is admissible: the vertical acoustic and buoyancy terms are the ones
Klemp et al. 2007 solve implicitly within every small step; here the small
steps carry no vertical term at all, and the implicit correction at the end of
the half step applies the vertical acoustic operator to the whole increment.
The substeps see the vertical coupling only through the frozen slow forcing.
This is the same structure as the control, where the explicit horizontal
update and the implicit vertical correction are also split within the stage;
the only change is that the horizontal acoustic part of the explicit update
is now substepped. The linear analysis of Section 3.3 is horizontal only; a 2D
(x1, x2) version with the implicit vertical operator is the first item of the
proof plan after the cost measurement, because a Lamb-mode or horizontal
gravity-wave instability of the split would appear there and nowhere else.

Cost: one implicit correction per half step, as in the control (its cost v
enters the budget on both sides, Section 7). The alternative of calling the
correction in every substep would cost n v per half step and is not proposed.

## 5. Conservation and positivity (question 4)

Mass and energy: every substep update is the divergence of a face flux
(F_fast at the two cells of each face), and the slow part is a face flux as
today, so the half-step increment is the divergence of F_slow + (1/n) Σ_k F_fast(δ^k)
per face. The accumulated face flux is posted to the flux register exactly as
the stage flux is today; the x1 implicit correction and the seam reconciliation
read the register as now. Mass and energy are conserved to round-off in flux
form.

Tracers and species: advanced once per half step with the substep-averaged mass
flux (Klemp et al. 2007), through the same scalar flux path and the same
`flux_positivity` limiter as today, so a constant mixing ratio is preserved
exactly and positivity holds at the advective CFL (the big step is at or below
the control's advective limit by Section 3.3). Species rows have no fast part;
the acoustic perturbation moves mass, not composition, which is the
"composition held fixed" projection of round 1 made exact.

Floors: the conserved limiter runs after each half step on both arms through the
same `advance_local` call, since the multirate arm is the control's stage loop.
Round 1's open note ("control species clips unmeasured; clip rule one-sided")
closes by construction: the clip count and the 1e-8 × row-max rule of commit
ab649c1b are applied to the stage state in the same code path for n = 1 and
n > 1. The harness prints them for both arms.

Positivity inside the substeps: the perturbation δ is not floored between
substeps (it is small, O(h R)); a negative δ_ρ cannot occur at the substep
Courant number used (≤ 0.83, first-order in δ), and the stage-end limiter sees
the summed state. This is the same place the control floors.

## 6. Cubed sphere and GPU (question 5)

Halo: each substep needs δp and the face-normal δu (equivalently δρ, δm, δE)
of the neighbouring cell across every x2/x3 block boundary and panel edge: one
ghost layer, three to five rows, n times per half step, against the three-layer
full-state exchange once per half step today. Panel edges: the perturbation's
normal momentum is rotated with the owner-copy seam rotation of round 1
(`cart_to_face_rows_` on one row), and the ghost δp is a scalar. No
interpolation is needed for piecewise-constant face states. The exchange
pattern is the one lane B's frozen action already runs (its non-interpolating
cross-panel face-state path), so the seam code exists.

GPU: the substep is two kernels per direction (momentum forward update with
the face flux, then mass/energy backward update) plus the one-ghost exchange;
the frozen coefficients ρ̄, c̄, h̄, ū per face are computed once per half step
(one kernel). On one GPU the halo is a device copy; across nodes it is a small
UCX message per substep whose latency is the cost item Linfeng's review
should price. Round 1's frozen action (which included its own one-row halo and
seam exchange) measured 0.11 s per call for six panels on the L40S in one
process; the substep operator is a strict subset of that work.

## 7. Cost and go/no-go before any lane (question 6)

Definitions: Δt_c the control's step (acoustic-limited, CFL 1.4 on |u| + c);
Δt the multirate big step, ρ = Δt/Δt_c; R the deck's ratio of the wind limit to
the acoustic limit (Xi's definition, 4.4 on the ice-giant deck); C_0 = c Δt_c/dx =
1.4/(1 + M) the control's acoustic Courant number; C_sub = 0.83 the substep
limit; v the vertical implicit correction's cost per half step as a fraction of
one slow RHS; s the substep operator's cost (kernels plus its halo exchange) as a
fraction of one slow RHS. Both arms do four half steps per step, each with one
slow RHS and one implicit correction.

Cost per unit simulated time, relative to one RHS: control 4(1 + v)/Δt_c;
multirate 4(1 + v + n s)/Δt. Hence

    S = ρ (1 + v) / (1 + v + n s),      n = ceil( ρ C_0 / (2 C_sub) ),
    S > 2  iff  s < s_max(ρ, n, v) = (1 + v) (ρ/2 − 1) / n.

ρ is the smaller of the wind limit R and the linear advective limit of Section
3.3 (M C ≤ 1.2 to 1.7), with the control's 1.4 taken as its CFL.

| deck | M | R | ρ used | n | s_max (v = 0) | s_max (v = 0.3) |
|---|---|---|---|---|---|---|
| ice giant | 0.29 | 4.4 | 3.9 (linear limit 4.2/1.085) | 3 | 0.32 | 0.41 |
| 10 km channel, slow wind | 0.31 | 4.2 | 4.0 | 3 | 0.33 | 0.43 |
| 10 km channel, fast wind | 0.14 | 8.3 | 8.3 | 7 | 0.45 | 0.59 |
| jupiter_gcm, developed | ≈ 0 | 3.7e4 | 6 (chosen) | 6 | 0.33 | 0.43 |
| jupiter_gcm, developed | ≈ 0 | 3.7e4 | 12 (chosen) | 11 | 0.45 | 0.59 |

R for jupiter_gcm was measured on the developed checkpoint of the round 1
harness with the same rates as the lane B wind cap: max face-normal wind rate
2.9e-8 s⁻¹ against the sound rate 1.09e-3 s⁻¹ (standard checkpoint: 6.3e-9),
so the wind limit is 3.7e4 times the acoustic one and never binds; the big step
there is chosen for accuracy and for the measurement. The channel enters only
through its R, as agreed (its M is derived from R at equal CFL numbers).

What the numbers say: the gate is cleared on the ice-giant deck if one substep
(two kernels and a one-ghost exchange, per direction) costs less than a third
of one slow RHS, half of it if the vertical correction is 30 % of the stage.
Round 1's measured frozen action, which did strictly more work, gives s ≤ 0.30;
so the margin is real but not large on the ice-giant deck, and it is the
measurement that decides. The largest substep cost that still clears 2x is the
s_max column; the prototype's s is compared against it.

What limits jupiter_gcm instead of the wind: the slow operator's own stability
(the linear limit is unbounded at M = 0 only because the advective speed is
zero; the x1 advection, sources and the implicit correction's own cap,
`native_remaining_dt` in the harness, are unchanged from round 1) and
accuracy: the gravity-wave and Lamb-mode phase speeds of the big step. A
developed-state ρ of 6 to 12 is the proposed measurement range, as in round 1's
C = 2 and 4 arms.

## 8. Proof plan and the measurement before anything is built

Step 0, split-flux control: implement F = F_slow + F_fast in the stage flux
kernel (both arms), run the control (n = 1) against today's main on
jupiter_gcm for the round 1 window and report the per-row difference (expected
round-off; this is the ULP-level check of Section 2.4). No timing claim before
this.

Step 1, n = 1 bit check: the multirate arm with n = 1 against the split-flux
control, same deck, same checkpoints as round 1: every conservative row
identical by the bits over the 30000 s window. Cheng's agent's "check n = 1 by
the bits" item.

Step 2, substep cost s (the go/no-go number): in the round 1 harness on
jupiter_gcm, developed checkpoint, six panels in one process on the L40S (and
on the GH200 if Xi wants the machine dependence): time (a) one slow RHS (the
control's stage with the implicit correction, as `control_native_stage` is timed
today), (b) the implicit correction alone, to get v, with the hydro verbose
section timers that `forward_into` already has (`report_time("Implicit")`),
and (c) the substep operator: the frozen-coefficient kernel per half step plus
n substeps with their one-ghost exchange, synchronised the same way as round
1's action timer. Report s = (c per substep) / (a) and v = (b)/(a − b), and put
them into the s_max table. This is the "minimal substep-operator prototype":
it needs the fast flux kernel, the perturbation halo exchange with the seam
rotation on one row, and the forward-backward loop, and nothing else (no
tracer path, no limiter changes), because s is a property of the operator.

Step 3, stability on the deck: n = ceil(ρ C_0/(2 C_sub)) at ρ = 6 and 12 on
jupiter_gcm, 30000 s, retries and clips reported as in round 1, plus the 2D
(x1, x2) linear analysis with the implicit vertical operator (Section 4).

Step 4, go/no-go: S from the measured s and v in the closed form for the
ice-giant deck and the channel, and the measured step time on jupiter_gcm at
ρ = 6 against the control at 1.4 over the same simulated time, timed steps
only, captured rk3s4 control at its current CFL as the bar.

Then lanes. Nothing in steps 0 to 3 changes src outside the stage flux kernel
and the harness.

## 9. Open points for the reviewers

1. (Jiachen) The MIS-on-Shu–Osher structure keeps `rk3s4` but freezes the slow
   forcing per half step; the third-order accuracy of the split is the one of
   WS2002 (they report third-order convergence for the RK3 split), not formally
   proven here for SSPRK(4,3). If the review wants a formal order statement, the
   MRI-GARK order conditions of Sandu 2019 apply to the half-step structure with
   constant γ and I will write them out.
2. (Linfeng) The per-substep exchange on six nodes is the one cost the single-GPU
   measurement cannot give. The closed form takes s as measured on one GPU; the
   six-node s is s plus the exchange latency per substep over one RHS, which
   Xi's GH200 job can measure with the same harness.
3. (Cheng's agent) The n = 1 identity holds against the split-flux control, not
   against today's main (round-off apart). If the bar is "today's main by the
   bits", the control itself must keep the unsplit kernel and the n = 1 check
   becomes a round-off check; I recommend the split-flux control so that the
   check is exact.
4. The 2D substep Courant penalty (√2) and the seam rotation cost are the two
   places where the one-dimensional analysis can be optimistic; both are in the
   step 2/3 measurements.
