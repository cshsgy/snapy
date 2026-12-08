# Horizontal time step, round 3: variant B built properly (design delta r3 against draft r2)

Author: Sihe Chen. Reviewers: Zoey (CUDA, exchange path, capture) and Cheng's
agent (whole design, proof plan). Base: `docs/horizontal-multirate-design-draft-r2.md`
(5d9bf1b7, no-go of round 2) and its notes; this file states only what changes.
Everything not named here (base scheme SSPRK(4,3), WS2002 restart form, full-
forcing form, vertical coupling, tracers by the substep-averaged mass flux,
positivity and the common clip rule, the harness of round 1) stays as in r2.
Revision 7 folds the reviews of e6360158, cdc95206, 9e62abeb,
c9a0e221, 30bd90fe and 6db46298 by Zoey, Cheng's agent and Jiachen, and
Xi's rulings: §9 lists every finding and where it went. Revision 8 (this
file, docs only, after the step-2 reviews of 1a7c8913) records Xi's step-2
rulings in §2 (the exchange path of the momentum rows), §7 test 11 (the
seam-exchange tolerance) and §7 (iv-b) (the growth rule as an arm
comparison); §9 lists them.

## 0. Summary

* The fast operator is no longer the piecewise-constant HLLC fan of r2 §2.3. It
  is the control's own horizontal acoustic operator at rest: upwind5
  reconstruction of the two acoustic characteristics of each horizontal
  direction and the Godunov (exact linear Riemann) flux, linearised about the
  step state and frozen (variant B of `docs/notes/diag2d_c.py`). The slow part
  is the advective residual, everything else of r2 is unchanged.
* Why: in 2-D with wind the r2 split is unstable from C ≈ 0.3–0.5 for every n
  (vorticity-like mode, `docs/notes/diag2d_b.out`); with B the restart form is
  stable to C 4.44 with exact fast integration at M 0.29 and the forward-
  backward substeps reach it from below (`diag2d_c.out`).
* Step 0 (measured, Xi 1796690891, probe 668f251f, six GPUs, one panel each):
  T_stage 29.70 ms, T_once 0.234 ms, B's compute 0.77 ms per substep, one
  captured exchange 0.60 ms, gating T_sub (two captured exchanges) 2.067 ms on
  the slowest rank. With n_i = ceil(n c_i) a step has 34 substeps at n 11 (3n+1
  at odd n: 6, 11, 6, 11), so the bound is 4 (3 T_stage/1.5 − T_stage −
  T_once)/34 = 3.467 ms (60 %) and S = 1.876 from the probe (Zoey's finding 1;
  the step 0 post said 3n, 3.571 ms and 1.90). On finer wavenumber grids the
  margin rule gives n 13 (Jiachen's finding 3, §5): 40 substeps, bound
  2.947 ms (70 %), S = 1.76. Without capture T_sub is 4.52 ms and fails every
  bound.
* Decisions in this delta: two exchanges per substep (§3, fixed before step 2);
  the exchange capture is the existing segment capture of `StageExecutor`
  (pack | host | unpack through `exchange_cut`), no new capture code (§4); the
  gate run uses strict execution, so a capture failure stops it (Xi's ruling,
  §4, §7); n = 13 at ρ 3.0 is the model's number on fine wavenumber grids and
  is confirmed in 3-D by the stable-n scan (iv-b), a gate item (Xi's ruling,
  §5, §7); ρ 3.3 is out (§5);
  the seam-cell correction is applied per stage (§2; Cheng's agent's
  recommendation, confirmed by Xi 1796692452).
* Gate (Xi 1796689600): measured S ≥ 1.5 end to end on the six-GPU ice-giant
  deck with (i), (iii), (iv), (iv-b) passing. The probe's 1.76 at n 13 leaves
  room for B's full operator in src to cost about 2.0× the probe's measured
  compute share (§6).

## 1. The fast operator (replaces r2 §2.3)

Frozen coefficients from the step state u0 per cell: ρ̄, c̄, ρ̄c̄, h̄ (= c̄²/(γ−1)
in the at-rest form; the ū parts of the energy flux are slow); per face the
arithmetic means of the two cells. Perturbation rows carried: δρ, δm_2, δm_3,
δE, with δp_fast = (γ−1) δE (one pressure law, derived once in the pressure
paragraph below; r2's δp with the ū·δm term is not used in the fast operator)
and δu_n the at-rest velocity perturbation of the paragraph below.

Per horizontal direction n (x2, then x3; dimension by dimension, as the control):

    w± = δp ± ρ̄c̄ δu_n                                  (cell values)
    w+_f = upwind5(w+; cells f-2 .. f+2), w-_f = upwind5(w-; cells f-1 .. f+3)
    δp*_f = (w+_f + w-_f)/2,   δu*_f = (w+_f − w-_f)/(2 ρ̄c̄)_f
    F_m,n = δp*_f,   F_ρ = ρ̄_f δu*_f,   F_E = h̄_f F_ρ

`upwind5` is the linear fifth-order upwind reconstruction (the optimal weights
of WENO5, no nonlinear weights: the operator must stay linear for the restart
form and its stability analysis). The Godunov state of a linear acoustic system
is exactly the upwind pick of each characteristic, so this is the control's
acoustic flux at rest and at linear weights.

Face frame on the sphere (Cheng's agent's finding 2): on the gnomonic grid the
control forms its face states in the local orthonormal frame of the face and
returns the flux to covariant components (`prim2local2_`/`prim2local3_` and
`flux2global2_`/`flux2global3_` of `src/coord/gnomonic_equiangle.cpp`, with the
face metric g22, g23, g33). B does the same: δu_n in w± is the face-normal
component of (δm_2, δm_3)/ρ̄ in that frame (the `rotate_face_rows` transform
with T22, T32, T33 of the face), the Godunov state is formed there, and the
momentum flux (F_m,n, 0) is taken back to covariant components with the
`flux2global` transform before the divergence; call this pair of transforms
R_f (prim2local on the way in, flux2global on the way out), the symbol used
below. On a Cartesian grid both
transforms are the identity. Without this B is not the control's acoustic
operator on the sphere; the probe left it out (cost only) and the arithmetic
is a per-face 2×2 product, charged in §6.

Pressure linearisation (Zoey's finding 2; Jiachen's finding 1 of
1796692498). The stored EOS gives p = (γ−1)(E − ½ m·u) with the kinetic
energy from the covariant momentum raised to contravariant components
(`src/eos/ideal_gas_impl.h:21-34`, `coord_vec_raise_impl`), so its frozen
Jacobian is δp = (γ−1)(δE − ū·δm + ½|ū|² δρ). B's fast operator is the
operator at rest: it uses δp_fast = (γ−1) δE only, and the ū·δm and |ū|² δρ
parts stay in the advective residual, evaluated once per stage in R(Y_j).
The fast operator never adds a c̄² δρ term on top of this: δρ is advanced by
F_ρ and δE by F_E = h̄ F_ρ with h̄ = c̄²/(γ−1), which is the same acoustic
response once, not twice (the probe's c̄² δρ stand-in was a cost device and is
not the design). For a general EOS the frozen partials at rest replace
(γ−1). δp_fast does not depend on δm, so it is not recomputed after the
forward update; it changes only with δE in the backward update. δu_n in w±
is formed as the control forms its velocity: the covariant momentum rows are
divided by ρ̄ and raised to contravariant components at the cell
(`coord_vec_raise_impl` with the cell cosine, `src/eos/ideal_gas_impl.h:27`)
before the face transform of §1 takes the face-normal component; feeding
covariant components into that transform would be wrong (Jiachen's finding 1
of 1796692808: at g23 = 0.4 and covariant (0, 1) the direct projection gives
zero normal velocity, the raised one −0.436). It is the at-rest velocity
perturbation, not a physical change of the wind. The backward fluxes F_ρ and
F_E hold the pressure of the substep's start (the old δE) and use the
updated velocity, as the forward-backward model does. Discrete consistency
at rest: with the area-weighted divergence and the signed metric pressure
source S_n of the substep below, a uniform δp at rest gives δp*_f = δp on
every face and the momentum tendency D_n(R_f^{-1}(δp, 0)) − δp S_n cancels to
round-off on the gnomonic grid, as the control's pressure terms do (test 10
in §7). That the ū·δm and |ū|² δρ parts can be left to the slow residual in
conserved variables is a hypothesis from the (p, u, v) model, which has no
such split (Zoey's re-review); the n = 1 check (i-b) and test 10 exercise it.

Rows per exchange (Zoey's finding 2): the backward flux reads δu from the
ghosts, so the exchange after the forward update has to refresh the momentum
rows; the next forward flux reads δp and δu, so the exchange after the
backward update has to refresh δρ and δE (δu is already fresh). Both
exchanges go through the conserved exchange path with the full `hydro_u` row
layout (§2), so each carries five rows; the probe, which sent the four
perturbation rows in both rounds, measured the same volume. A trimmed layout
per round (three momentum rows, then two scalar rows) is a step 2 option, not
assumed in §6. The face stencil spans cells f−2
.. f+3: with the deck's three ghost layers the faces 2 .. N−4 of a block are
computable and they are exactly the faces of the interior cells 3 .. N−4.
There is no slack: nothing in the first ghost layer can be updated from local
data (this decides §3).

Substep in conserved variables (Jiachen's finding 1; forward-backward as r2
§3.2, τ = c_i dt / n_i). On a panel with cell volume V_c, face areas a_f and
the face frame of the paragraph above, writing D_n(F) = (1/V_c) Σ_{f ∈ faces
in direction n} ± a_f F_f for the divergence of a face flux along the
horizontal direction n ∈ {x2, x3}:

    forward:   δm_h ← δm_h − τ Σ_n [ D_n( R_f^{-1}(δp*_f, 0) ) − δp S_n ]
    exchange (momentum rows fresh)
    backward:  δρ ← δρ − τ Σ_n D_n( ρ̄_f δu*_f )
               δE ← δE − τ Σ_n D_n( h̄_f ρ̄_f δu*_f )
    exchange (δρ, δE fresh)

where δm_h = (δm_2, δm_3) are the covariant momentum components the state
carries, R_f is the face transform of §1 (prim2local on the way in, flux2global
on the way out, so the momentum flux (δp*, 0) in the face frame returns as
covariant components), δu*_f and δp*_f are the Godunov state from the
upwind5 characteristics built with the face-normal δu in the face frame, and
S_n = D_n(R_f^{-1}(1, 0)) is the divergence of the unit face field of
direction n (a frozen cell-local vector, computed once from the grid), so
that the bracket vanishes identically for a uniform δp. This is the control's
own −D + S form of the momentum update (the pressure-flux divergence minus
the lateral geometric pressure source of the hydro step on the gnomonic
grid, `hydro_forward.cpp`) applied
to δp, with the sign fixed by that cancellation and not by convention
(Jiachen 1796693560, 1796693828); S_n is the same Christoffel combination
the control's source uses on the gnomonic grid, and test 10 in §7 checks the
cancellation discretely. Nothing else of the
control's horizontal operator is in the fast part: the frozen wind ū enters
only the slow residual (advection of δ at ū, the ū·δm part of δp, the ū parts
of the energy flux), which is evaluated once per stage as part of R(Y_j) and
is a constant forcing inside the substeps (full-forcing form, r2 §2.3). The
vertical rows (δm_1, the x1 fluxes) are untouched by the fast operator. The
probe implemented the x2/x3 divergence with the physical spacing and no face
frame or metric source (cost only).

What is unchanged: the full-forcing form v' = Σ w_ij R(Y_j) + L(v − Ȳ_i) with
L the operator above, the restart from u0 per stage, n_i = ceil(n c_i), the
accumulation of the fast face flux into the flux register, tracers once per
half step by the substep-averaged mass flux, the stage-end limiter on the
summed state, the vertical implicit correction once per half step.

n = 1 (Jiachen's finding 2, stated exactly). With n = 1 each stage i runs one
forward-backward substep of length c_i dt from u0 with the constant forcing
F_i = Σ_j w_ij R(Y_j) (full-forcing form, r2 §2.3; w_ij = a_ij / c_i): the
forward step gives δm_h^(1) = c_i dt [F_i,m + L_m(u0 − Ȳ_i)] with L_m the
momentum rows of the fast tendency operator (L δ = −div F_fast(δ)) acting on
the perturbation of u0 from the forcing state Ȳ_i = Σ_j w_ij Y_j, and the
backward step gives δρ^(1), δE^(1) = c_i dt [F_i,(ρ,E) + L_(ρ,E)(u0 − Ȳ_i;
δm_h^(1))], where the mass/energy rows read the just-updated momentum. The stage state is Y_i = u0 + δ^(1). The
explicit `rk3s4` stage is Y_i^rk = u0 + c_i dt F_i = u0 + dt Σ_j a_ij R(Y_j).
The expected difference is therefore

    Y_i − Y_i^rk = + c_i dt L(u0 − Ȳ_i)  +  c_i² dt² (backward-reads-forward term),

with the sign of the full-forcing ODE v' = F_i + L(v − Ȳ_i) (L the tendency
operator, L δ = −div F_fast(δ), r2 §2.3; the e6360158 text had the sign
reversed): the first term is the splitting term of r2 §2.4 (zero for the stage
forced by Y_1 = u0 alone, O(dt²) per step overall because u0 − Ȳ_i = O(dt)),
the second the forward-backward coupling, which is O(dt²) per stage and not
smaller, because the backward flux reads a momentum already changed by the
O(dt) stage forcing, in the first stage too (Jiachen's finding 2 of
1796692808, Cheng's agent's re-review). Summed over the step the difference
to `rk3s4` is O(dt²) per step, O(dt) over a fixed window, with a nonzero
leading coefficient on a smooth case. Jiachen's frozen-model check of this
(48-cell acoustic mode, M 0.29) gave 4.0022 for one step and 2.0027 for the
20/40-step window. That is what (i-b) in §7 measures, at a dt where n = 1 is
stable; it is a check of the splitting term's order, not a round-off
identity: with B, as with r2's operator, n = 1 is not the explicit step to
round-off. The round-off identity is (i-a): the fast operator identically
zero in the same loop, 1e-13 per row against main (§7).

## 2. B in 3-D on the cubed sphere (replaces r2 §6, first paragraph)

The operator acts on each panel's gnomonic directions separately (with the
face frame of §1). The perturbation is carried in the full `hydro_u` row
layout, (δρ, δm_1 = 0, δm_2, δm_3, δE), and exchanged through the conserved
interpolating path the probe timed: `MeshBlockImpl::exchange` with
`SyncOptions().type(kConserved).interpolate(true)` on the perturbation
tensor alone (not `exchange_state`, which would also run a species round). That layout is required, not a convenience: the cubed-sphere
exchange rotates rows IVX..IVX+2 together as one momentum vector with the
metric cosine (`_transform_velocity_`, `src/layout/cubed_sphere_layout.cpp:207`),
panel frame to the local geographic frame at both ends; a four-row tensor
would have δE rotated as a momentum component (Cheng's agent's finding 1). δρ
and δE are scalars and pass through unrotated. The fast operator writes no
δm_1 and reads none: the row carries the stage's forcing increment of the
vertical momentum, and across a seam the rotation of the full vector gives
the ghosts of δm_1 the radial part of the neighbour's horizontal momentum,
which the operator does not read (test 11 reports it). In the code the
multirate `exchange_` calls `_pmb->exchange` with `interpolate(true)` and its
own phyid, so the rows go through main's seam exchange and panel rotation,
and no interpolation lives in `multirate.cpp` (Xi 1796710427; confirmed by
Cheng's agent's trace of 1a7c8913).
The rotation is this cell-centre conserved-momentum transform, not the
owner-copy `cart_to_face_rows_` of the flux path (the e6360158 text was
wrong on this). The characteristics w± are formed after the exchange, in each
panel's own frame and direction, from the rotated ghost momentum, so the
stencil across a seam reads values already in the local frame; no second
rotation is applied to w±. The perturbation rows carry no species, so the
substep exchange is that one conserved round (no kScalar round). Corner ghosts are not read: the stencils are lines along x2 or x3
through interior cells, so a cell that is a ghost in both directions never
enters (Cheng's agent's finding 9).

On a seam face the two panels compute their own Godunov flux from their own
(interpolated) ghosts, so the two fluxes are not identical to round-off. The
per-substep updates use each panel's own flux. Mass and energy are then made
exact per stage by the seam-cell correction below, written out here in full
(Zoey's round 2 finding B2, 1796678944; Cheng's agent's finding 3), applied
once per stage (Cheng's agent's recommendation; the alternative, once per
step on the summed flux, would correct seam cells with a flux the stage
limiter has not seen). Block faces inside a panel need none of this: both
sides hold the same values after the exchange and compute the same flux.

Seam-cell correction, per stage:
1. Owner. The owner of a seam face is the block with the smaller global rank
   (`SeamOwner::lower_rank`, `src/layout/seam_register.hpp`), the convention of
   `reconcile_panel_seams`.
2. Accumulation. During the stage each panel P accumulates, on each of its
   seam faces f and for each row, A_P(f) = (1/n_i) Σ_k F_P^k(f): the
   substep-averaged fast flux it advanced its own seam cell with, in P's
   covariant face basis (the quantity r2 §5 posts to the flux register).
3. Mapping. At the end of the stage the owner's A_owner is sent to the
   non-owner and mapped exactly as `reconcile_panel_seams` maps the slow
   flux: along the panel edge (reversed where CS_FACE_EDGES says so), every
   row times −1 where the two normals are opposite, the momentum rows through
   the global Cartesian frame into the non-owner's covariant face basis. Call
   the result A_owner'(f).
4. Correction. The non-owner's seam cell c at face f receives, before the
   stage limiter and before the register post,
       U_c += − c_i dt (a_f / V_c) s_f [A_owner'(f) − A_nonowner(f)]
   per row, with a_f the face area, V_c the cell volume and s_f = ±1 the
   orientation of f's outward normal for c: the cell ends the stage as if it
   had been advanced with the owner's flux throughout. The owner's cell is
   unchanged.
5. Register. The non-owner's accumulated strip in the flux register is
   replaced by A_owner'(f), which is what `reconcile_panel_seams` does for the
   slow flux; the register then holds one flux per seam face and both cells
   were advanced with it. Mass and energy are conserved per stage to
   round-off.
6. Tracers. The stage mass flux of the species rows is the slow mass flux of
   the forcing state plus the reconciled A(f) for the density row (r2 §5), so
   on a seam face the non-owner's species see the owner's mass flux, the same
   flux its corrected density saw; a constant mixing ratio stays exact.
7. Cost. One send and one axpy on the seam strips per stage, ≤ 1.3 % of a
   step on Cheng's agent's estimate, inside the captured segment through a
   cut (it is a cross-block exchange).

Test consequences (Cheng's agent): the (i-a)/(i-b) runs and the 48Δx case in
§7 each include a configuration where the wave crosses a panel edge, so the
rotation of the perturbation rows and the seam reconciliation are exercised,
not only the in-panel operator.

## 3. Exchanges per substep: two (decision)

Gating count: two exchanges per substep, after the forward update and after
the backward update, as in the round 2 probe and as step 0 was measured.

The one-exchange variant (one round after the backward update) was timed in
the same step 0 run as a non-gating row: 1.62 ms against 2.067 ms, S 2.04
against 1.876 at n 11 with the 34 substeps of §5 (1.93 against 1.76 at n 13).
I argue against it, for the design and not for the cost:

* After the forward update the ghost momentum is stale until the next
  exchange. The backward flux F_ρ, F_E at the faces of the first three interior
  cells reads δu* from the stencil f−2 .. f+3, which reaches the ghost cells;
  with one exchange those hold the pre-forward δm on one side of a block face
  and the post-forward δm on the other. The two sides of every block face then
  compute different F_ρ at every substep: a conservation error at every block
  face and a first-order-in-τ inconsistency of the mass update, on the sphere
  on top of the seam mismatch of §2.
* Making one exchange valid needs the forward update in the ghost cells too,
  i.e. ghost layers deep enough for a second stencil: six for the perturbation
  rows. That is a second exchange geometry for four rows, a different nghost
  from the deck's, roughly twice the pack and unpack volume (the host step,
  0.35–0.39 ms per round, is mostly latency and would not halve), so the
  saving is less than the 0.45 ms per substep the row suggests.
* The gate does not need it: 1.76 at two exchanges and n 13 clears 1.5 with
  margin.

So the count is fixed at two now, before the step 2 branch, and the gate run
measures the two-exchange design (Cheng's agent's point). The one-exchange row
stays in the probe as information only.

## 4. Where the capture lives in src (new)

Not in tools/lane_b. The probe's whole-exchange `CUDAGraph` and its split
pack/unpack graphs were measurement devices; src already has the mechanism and
the substep uses it as is:

* `StageExecutor` (src/mesh/stage_executor.cpp) captures a block's stage as a
  sequence of segments. An exchange inside a captured stage goes through
  `exchange_cut` (src/mesh/exchange_cut.hpp): the pack (device copies into the
  fixed send buffers) is captured into the segment's open graph, the host step
  (the same-process rendezvous with its seam copies, or the communicator's
  sends, receives and waits) is kept and rerun at every replay, and the unpack
  (fixed receive buffers into the ghosts) opens the next graph. That is exactly
  the pack | host | unpack the probe timed: captured pack 0.03–0.06 ms, host
  0.35–0.39 ms, captured unpack 0.17–0.18 ms, 0.59–0.60 ms per round on six
  GPUs (Xi's tables, round 2 and step 0).
* The substep loop therefore runs inside the stage's captured segment with two
  exchanges per substep (2 n_i per stage: 68 per step at n 11 with 34
  substeps, 80 per step at the operating n 13 with 40), the forward and
  backward kernels captured between them.
  Across ranks each exchange is two host steps, the posts in `launch_exchange`
  and the waits in `finalize_exchange` (`src/mesh/meshblock_exchange.cpp:
  121-128` and `:136-141`), so the cached entries of one step's four stages
  hold about 136 cut steps at n 11 and 160 at n 13 (the report's `cuts` is
  that count over the cached entries, a snapshot, not a running total); the
  graph between a post and its wait is empty and silenced (`CutCapture::close`),
  so the kernel-graph boundaries per exchange are the two the probe's round
  already contains (Zoey's finding 3). No new capture code; the exchange
  buffers are the cached ones of the existing path (`host` must touch only
  storage that outlives the capture, as the header requires).
* Graph key: the substep count is not in `GraphKey`
  (`src/mesh/stage_executor.hpp:54-77`, which holds the state layout, store and
  config generations, block, stage, segment, the host dt where read, the
  implicit options and the thermo epoch). The stage index is in the key, so
  n_i per stage is determined by n alone; step 2 bumps the config generation
  when n changes (the mechanism the key already has for the implicit options),
  so a new n recaptures (Zoey's finding 5; Cheng's agent's re-review).
* Several blocks per process are supported by src (each block captures on its
  worker thread in thread-local mode and the cuts align across the blocks,
  `align_captures`), unlike the probe's one-block-per-process restriction, which
  came from capturing on the calling thread.
* The substep length τ = c_i dt / n_i changes with dt: it is read from the
  executor's device dt (V3 D, `StepDt::device`), not baked into a graph; n_i is
  fixed per stage; n enters the capture through the config generation (the
  graph-key bullet above), not the key itself. The frozen coefficients are built
  once per step in a captured kernel.
* Strict execution (Xi's ruling): `execution: auto` runs a stage as graphs
  when `capture_reasons()` is empty, else eager with the reasons logged once;
  `execution-strict: true` refuses any eager segment before launch
  (`check_strict`, `src/mesh/stage_executor.cpp:831-853`) and a capture error
  throws in every mode. The gate run uses strict execution, so a capture
  failure stops the run instead of producing a slower number; it is not a
  fallback. `advance_local` goes through the same executor (`run_local`,
  `src/mesh/meshblock_advance.cpp:108`), so there is no second path outside
  it. The harness prints `Mesh::execution_report()` per rank at the end
  (`StageExecutor::report`: captures, replays, eager, host, graphs, cuts,
  seam_captures, seam_replays), and the gate reads them per rank, from that
  rank's own report, as the executor keeps them (Xi 1796696045; Zoey and
  Cheng's agent on rev 6): `captures` is incremented once per capture of a
  (block, stage, capturable segment) entry (`StageExecutor::capture`);
  `graphs` is the number of such cached entries; `replays` is incremented
  once per visit of a cached entry (`StageExecutor::replay`), whether or
  not the entry holds cuts; `cuts` is a snapshot of the host steps inside
  the cached entries, not a running total; `eager` is incremented once per
  visit of an eager segment (`run_segments`); `host` is incremented once per
  visit of a host-exchange segment scheduled in the stage (`run_segments`),
  of which the Mesh path of the gate deck has none, its stage-end exchange
  running outside the executor. The identities checked, per rank: eager = 0
  (0 by construction under strict); after step 1, captures = graphs =
  replays, each entry captured once and replayed once; for every later step
  k, replays(k) − replays(k−1) = graphs, captures constant and cuts
  constant, as long as nothing is re-captured; host grows per step by the
  number of host segments scheduled that step, 0 on this deck. Step 1 is
  checked on its own, the later steps as deltas (Cheng's agent's finding 5
  and re-reviews; Jiachen 1796694372, 1796695290). A violation makes the run
  invalid
  for the gate, not merely slower: the eager substep costs 4.52 ms and fails
  every bound.
* Subdivided panels (more than one block per panel) make two rounds per
  exchange (`src/mesh/meshblock_exchange.cpp:47-58`); the six-GPU deck has one
  block per panel and is not affected (Zoey's finding 8).

## 5. Stability of B with wind (replaces r2 §3.3 for the 2-D case)

2-D restart-form model (`docs/notes/stab_restart_2d.py`: dimension-by-
dimension upwind5 on the characteristics, mean flow M c along x, 33×33
wavenumbers, tolerance 1e-6), fast operator = L at M 0, slow = L − L(M 0)
(`diag2d_c.py`), forward-backward substeps with n_i = ceil(n c_i):

| quantity (M 0.29 unless stated) | value | source |
|---|---|---|
| exact fast integration, C_max | 4.44 (32+ at M 0) | diag2d_c.out |
| FB, C_max at n 8 / 12 / 16 | 3.47 / 4.06 / 4.22 (per substep 0.43 / 0.34 / 0.26) | diag2d_c.out |
| per-substep limit at M 0 | 0.67 | diag2d_c.out |
| ρ 3.0, C_big 3.256: n stable raw / at margin 0.81, 33×33 grid | 6 / 11 (n 10: 1.0009) | stab_B_n.out |
| the same on 65×65 and 129×129 grids | raw: n 11 stable, n 6 1.00009; margin: n 11 1.00038/1.00042, n 12 1.00018/1.00020, n 13 stable | stab_B_fine.out |
| ρ 3.3, C_big 3.581: n stable raw / at margin 0.81 | 9 / 40 (C 4.42 against the 4.44 limit) | stab_B_n.out |
| control, 2-D model | 1.23 (M 0), 1.02 (M 0.29) | stab_restart_2d.out |

C_big = ρ · 1.4/(1+M) as in r2 §7; the margin rule is r2's (stable at
C_big/0.81, 0.81 = 1.4/1.73 the control's 1-D margin). ρ 3.3 at the margin
needs n 40 and its bound (4 (3.3 · 29.70/1.5 − 29.70 − 0.234)/(3 · 40) =
47.2/40 = 1.18 ms, N_sub 120) is at or below the two captured exchanges
alone (1.18–1.20 ms), so it is out before any run (Xi 1796689874).

Wavenumber resolution (Jiachen's finding 3): the 33×33 grid misses slow
growth at the margin point. On 65×65 and 129×129 grids (`stab_B_fine.out`,
same model and tolerance) the margin point C 4.02 at n 11 has spectral radius
1.00038 and 1.00042 per step, n 12 1.00018 and 1.00020, and n 13 is stable on
both; the raw point C 3.256 at n 11 is stable on all three grids (n 6 reaches
1.00009 on the finer ones). So the margin rule gives n 13, not 11, once the
grid is fine enough, and the figures of this delta are restated for n 13:
N_sub = 40 substeps per step, bound 4 (3 T_stage/1.5 − T_stage − T_once)/40 =
2.947 ms against the measured T_sub 2.067 ms (70 %), S = 356.4/(119.74 + 40 ·
2.067) = 1.76 from the probe. The operating point of round 3 is therefore
ρ 3.0, n 13 (per-substep Courant 3.256/13 = 0.25 against B's per-substep
limit of 0.34 at n 12 and 0.26 at n 16 with wind), with n 11 kept in the
tables as the 33×33 figure. The growth the finer grids expose is slow:
1.0004 per step doubles in about 1700 steps, which no 114-step window can
see; this is why the model's n, not the 3-D scan, sets the margin against
slow growth, and why (iv-b) in §7 states its detection floor.

Caveat (Zoey, Cheng's agent): the model's control limit is 1.23 (M 0) / 1.02
(M 0.29) on c dt/dx against production's cfl 1.4 on (|u|+c) dt/dx: the model is
linear upwind5 with a Godunov flux, dimension by dimension, without the x1
implicit correction, WENO's nonlinear weights or the HLLC fan on nonlinear
data. So n 13 (n 11 on the coarse grid) is the model's number. The 3-D scan
of §7 (iv-b) on the ice-giant deck with wind and seams confirms it against
strong instability and against effects the model has not got (seams, the
face frame, the implicit vertical, nonlinear data), and the gate tolerates an
upward correction. With N_sub(n) = Σ_i ceil(n c_i) substeps per step over
c = (1/2, 1, 1/2, 1), i.e. 3n for even n and 3n+1 for odd n (34 at n 11, 36 at
n 12, 40 at n 13, 58 at n 19), S = 356.4/(119.74 + N_sub(n) · 2.067) at the
probe's T_sub: 1.876 at n 11, 1.84 at n 12, 1.76 at n 13, 1.66 at n 15, 1.540
at n 18 and 1.487 at n 19, so the last n that passes S ≥ 1.5 is 18 (Zoey's
finding 1, Cheng's agent's findings 4 and 6).

1-D: B's fast operator and the slow residual commute exactly in 1-D (both are
functions of the same upwind5 symbol), so the 1-D restart form shows no
splitting instability; the 1-D numbers of r2 §3.3 are superseded by the 2-D
ones above.

Criterion (iii), 48Δx right-moving acoustic mode after one period, 1-D model
of r2 §3.4 with B (`docs/notes/stab_B_amp.py/.out`): control at C0 1.085
0.9992 (34 steps); B at ρ 3.0, C 3.256: exact fast 0.9994, FB n 11 0.9996,
ratio to the control 1.0004; at ρ 3.3, n 11: 0.9994, ratio 1.0002. B does not
damp the resolved acoustic mode at these points (the fast operator is the
control's own at the substep Courant 0.30), where r2's split gave 0.990 at the
ice-giant point. (iii) passes in the model; it stays in the test list because
the 3-D run is the gate.

## 6. Cost (replaces r2 §7 with measured six-GPU numbers)

Step 0 run (Xi 1796690891; probe 668f251f, `--substep-probe true
--fast-operator B`, six GPUs, one panel per GPU, nghost 3, 30 substeps per
rank, captured exchanges bitwise equal to eager on every rank), slowest rank:

| quantity | ms |
|---|---|
| T_stage (control stage) | 29.70 |
| T_once (coefficient build, measured; 0.23–0.32 across ranks) | 0.234 |
| B's compute per substep (forward + backward, eager torch ops) | 0.77 |
| one captured exchange round (pack graph, host, unpack graph) | 0.60 |
| T_sub, two captured exchanges (gating; 2.011–2.067 across ranks) | 2.067 |
| T_sub, one captured exchange (non-gating) | 1.62 |
| T_sub, two eager exchanges | 4.52 |
| bound 4 (3.0 T_stage/1.5 − T_stage − T_once)/N_sub, N_sub 34 at n 11 | 3.467 (3.274 at n 12, N_sub 36) |

S = 4 ρ T_stage / (4 T_stage + 4 T_once + N_sub T_sub) at ρ 3.0: 1.876 at n 11,
1.84 at n 12, 2.04 with one exchange at n 11 (Zoey's finding 1; the step 0
post's 3.571, 1.90 and 2.06 used 3n); 1.76 and 1.93 at n 13. These are probe numbers; the gate is the end-to-end run
(§7).

The measured rows do not add exactly: 0.77 + 2 × 0.60 = 1.97 against the
measured 2.067 ms, so 0.87 ms of the gating T_sub is compute and overhead
(Zoey's finding 6). What src will add to that: the face-frame transforms of
§1, the face areas and volumes in the divergence, the EOS partials in δp, the
lateral metric source, the accumulation of the fast flux into the register and
of the mass flux for the tracers, and the per-stage seam correction. The bound
leaves 3.467 − 1.20 = 2.27 ms per substep for compute at n 11: 2.6× the
measured 0.87 ms (2.9× the isolated 0.77 ms); at the operating n 13 of §5 the
bound is 2.947 ms and the headroom 1.75 ms, 2.0× the measured compute share. That the src compute stays at or
below the probe's figure inside the captured segment is a hypothesis (the
probe's arithmetic is launch-bound and the launches are replayed in a graph);
only the gate run measures it (Zoey's finding 7). The per-exchange graph
boundaries are already in the measured round (§4).

The step 0 probe's simplified pressure update and its timing (Xi 1796692525):
the probe formed δp as c̄² δρ (one elementwise product of a cell row with a
frozen coefficient, `tools/lane_b/substep.cpp`, `godunov`), where the design
forms it as (γ−1) δE (one elementwise product of a different cell row with a
frozen coefficient). The operation count, the tensor shapes and the number of
kernel launches are the same; the characteristics, the two reconstructions,
the Godunov state, the three fluxes and the two divergences that follow are
unchanged, and so are the exchanges. The probe's timing therefore stands for
the corrected form and the six-GPU numbers need no rerun. What the probe
does not contain is listed above (face frame, metric terms, accumulations,
seam correction), and that is what the headroom is for.

## 7. Tests and GO criteria (replaces r2 §8)

Gate (Xi 1796689600): S ≥ 1.5 measured end to end on the six-GPU ice-giant
deck, with strict execution and a zero eager block-stage count on every rank
(§4), and the following passing. Each of (i-a), (i-b), (iii) includes a case
whose wave or state crosses a panel edge.

(i-a) Gate. Fast operator identically zero in the shared stage loop
(`substeps: 0` keeps every call and zeroes the fast tendency): every
conservative row within 1e-13 relative per row of unmodified main over the
30000 s window on jupiter_gcm (round 1 step 0 metric), on one and on six
blocks. Default path: with the multirate option absent the code is bitwise
identical to main on the existing CPU ctest list by name and on the round 1
step 0 CUDA parity receipt (this is the "bitwise default path" of the round 3
brief; the 1e-13 row metric is for the operator-zero path, whose sums are
reordered).
(i-b) Non-gating convergence check (Jiachen's finding 2 of 1796692498). At
the control's dt the n = 1 substep has a per-substep Courant number of 1.085,
above B's forward-backward limit (0.34–0.67), so the check runs at a stable
fixed-dt pair: dt_c/8 and dt_c/16 (per-substep Courant 0.14 and 0.07),
same deck, same start state (the developed checkpoint plus a 48Δx acoustic
seed of relative amplitude 1e-3 in p and u_n, the seed of (iii)). One step
schedule for both arms (Jiachen 1796693828): main and n = 1 take the same
fixed dt from the same state, with the control's dt limiter switched off so
no step is shortened, and the two are compared at matched physical times,
after the first step (t = dt) and at the window end (t = 160 dt_c/8 = 320
dt_c/16, the same simulated time for both members of the pair). Error norm: for each conservative row, max|Y − Y_main| over the interior divided by
max|Y_main|, maximum over rows; measured after one step and over a fixed
window of 160 and 320 steps (the same simulated time). Expected ratios when
dt halves: one step in [3.5, 4.5] (the splitting term +c_i dt L(u0 − Ȳ_i)
and the forward-backward coupling are both O(dt²) per step, the latter also
in the first stage), window in [1.7, 2.3]. One Cartesian and one panel-edge
case.
(iii) Linear model as above (`stab_B_amp.py`, rerun by Cheng's agent, byte-
identical); 3-D check on the ice-giant deck at ρ 3.0 and the gate n of
(iv-b), threshold 0.97 (Xi 1796692452; the model predicts 1.0004 and r2's
split sat at 0.990). Measurement (Jiachen 1796693828): the seed is a
48Δx-wavelength acoustic mode added to the developed checkpoint along one
horizontal direction of one panel (and, in the panel-edge case, straddling
an edge), relative amplitude 1e-3 in p with the matching u_n; the amplitude
is phase-independent and taken at one common physical time (Cheng's agent,
Zoey and Jiachen on revs 4 and 5). Seed and quadrature: s is the seed pattern
and q the same pattern with its phase advanced by π/2, both defined as
functions of the arc length along the seeded great circle (so across a
panel edge they are the same analytic wave written in each panel's local
frame), on a mask M that spans a whole number of half-wavelengths. The
amplitude is the least-squares fit of δp on {s, q} over M: (a_s, a_q) solve
the 2×2 Gram system [Σ s·s, Σ s·q; Σ s·q, Σ q·q] (a_s, a_q)ᵀ = (Σ δp·s,
Σ δp·q)ᵀ with the sums over M, and A = sqrt(a_s² + a_q²); δp is the run minus
an unseeded run of the same arm at the same dt. The fit is exact for the
seeded wave whether or not s and q are discretely orthogonal on M (Jiachen's
truncated-window case, 0.877 under the plain quadrature formula against 1.0
with the fit); on a mask where they are orthogonal with equal norms it
reduces to the quadrature formula. Time: both arms are evaluated at t* =
round(T/Δt_big) · Δt_big, where round() is round-half-up (a tie goes to the
larger step count), T = 48Δx/(c + U) with Δx the gnomonic cell length along
the seeded direction at the seed's centre, c the sound speed and U the wind
component along that direction at the seed's centre, taken from the
checkpoint in the panel that holds the centre (for the panel-edge case the
run also prints the other panel's c and U at the edge and the T they would
give, so a disagreement is visible; the centre's panel decides), all printed
by the run; Δt_big = ρ C_0 limit is the multirate step and the
control's step is Δt_big/3 (264 s against 88 s on the ice-giant deck, so
the control lands on t* exactly); both arms use fixed dt for this run. The
criterion is A_multirate / A_control at t*, at least 0.97. A real projection
at each arm's own nearest step would mix in the phase difference between the
two sampling times (about 0.97 for an undamped wave in the reviewers'
estimates) and is not used.
(iv) Gate. 1136 big steps on the ice-giant deck at ρ 3.0 at the gate n of
(iv-b) (13 unless the scan moves it): 299904 s at the 264 s step, the one
endpoint used for the growth rule, the cost table and the control bracket
(Jiachen 1796694372; "300000 s" elsewhere in this file means this run).
Common clip rule, clips counted and reported per rank as in round 1, no hard
clip, and the growth rule of (iv-b) applied over the whole run with the
step-10 baseline (factor-2 threshold 2^(1/1126) = 1.000616 per step). This single run is both the stability
run and the growth check at the gate n; r2's 30000 s window (114 big steps
= 30096 s here) is superseded for the gate n (Jiachen's finding 3 of
1796692808). (ii) and (iii) are measured
on this same n.
(iv-b) Gate (Xi's ruling; Zoey): the stable n measured in 3-D on the
ice-giant deck at ρ 3.0 with wind and seams. Rule (Cheng's agent's finding 4):
  * Window: 114 big steps per n for the scan (30096 s at the 264 s step of
    ρ 3.0; the gate n itself gets the 1136-step run of (iv)), not 2000 s.
    114 steps detect a growth factor of 2 at 1.006687 per step; a 2000 s
    window (8 steps) would see only growth
    above 1.09 per step, below the rates the model shows next to the limit
    (1.0009 per step at n 10). A run is about 25 s of wall time on six GPUs at
    the probe's times, so the scan is cheap.
  * Matched runs (Jiachen's finding 4 of 1796692498): every n starts from
    the same developed checkpoint with the same big step dt = ρ C_0 limit of
    the deck, so only n changes between runs.
  * Norm (Jiachen 1796695290): a dedicated per-row stage measurement, not
    the round 1 `max_rel` printer (which measures the limiter's floor clips
    and prints on rank 0 only). For each conservative row r and each stage
    i: N_r,i = max over ranks of max over the interior of |δ_r| at the stage
    end, divided by max over ranks of max over the interior of |U_r| at the
    stage start, both maxima reduced over the ranks by an allreduce before
    the division; δ is the multirate arm's perturbation from the stage's
    forcing state. Per step N_r = max over the four stages. A row whose
    reference maximum is zero is skipped, and such a row is therefore not
    monitored by the growth rule (it is still covered by the hard-clip and
    finiteness criteria). The reduced values are printed on
    rank 0 by a new record line (`growth_norm`), every step. The norm is
    that number alone; hard clips, retries and aborts are the separate
    criteria below (Jiachen 1796693560).
  * Growing (Xi 1796710427, replacing the single-arm reading): the rule
    compares the arms. For each row the stage-increment norm (the same
    measurement as above with the net stage increment U(end) − U(start) in
    place of δ, recorded on both arms) is read as its ratio between the end
    of the window and the step-10 baseline; the multirate arm's ratio over
    the control's ratio taken over the same simulated time (the control's
    value read at its step nearest the multirate arm's end time) must not
    exceed 2 (1.006687 per step relative to the control over 104 steps). The
    perturbation-norm reading of the multirate arm is printed next to it
    (`gate_summary.py` prints both readings per row; the verdict uses the
    stage-increment one), and the control's own ratio over the window is
    printed per row: when it is not flat the summary says so and the row is
    not read as clean, because the state is still adjusting under the
    control. Growing also when any hard clip (the 1e-8 rule of round 1)
    occurs, a step retry at a halved dt is taken, or the run aborts in the
    integrator. Stable otherwise. The reasons for the arm comparison: the
    perturbation norm and the stage increment are different quantities (for
    rows whose stage states differ a lot, the restart offset Ȳ_i − Y_{i−1}
    dominates |δ| while the net increment falls identically on both arms),
    and the run covers a fixed simulated time, so growth per simulated time
    decides whether a run survives. The gate deck is developed under the
    control scheme before the scan. A strict-execution refusal or
    a capture error is not growth: it makes the run invalid and is fixed
    before the scan continues (§4). A run that stops for a reason outside
    the integrator (node, launcher, I/O) is inconclusive: it is rerun once;
    a second such failure leaves that n inconclusive and the scan is reported
    to Xi for a decision, not counted as growing (Jiachen 1796695290).
  * Scan: start at n = 13 and step down by one until the first growing n,
    call it n_g (stop at n = 4 if none grows: then n_g = 3 by convention).
    If n = 13 grows, step up by one until the first stable n and continue up
    until two consecutive n are stable; n_g is then the last growing one.
  * Gate n = max(13, n_g + 2): the model's fine-grid margin n is the floor
    (§5), the 3-D scan can only raise it. The gate n is then itself run
    stable before it counts: if it was not in the scan (13 stable, 12
    growing gives 14), a 114-step run at the gate n is added and must be
    stable, and the 1136-step run of (iv) at the gate n must pass its growth
    rule. S is recomputed at the gate n from the measured step times; the
    gate fails by cost if the gate n is above 18 at the probe's T_sub
    (recomputed with the gate run's T_sub).
  * Detection floor, stated: the 114-step scan windows detect growth of
    1.006687 per step and more; the 1136-step run of (iv) at the gate n
    (1136 steps) detects 1.000616 per step and more. The slow growth the
    model shows next to the margin (1.0004186 per step at n 11 on fine grids,
    1.61× in 1136 steps) is below both and is excluded by the model's n 13,
    not by any 3-D run (Jiachen's finding 3, Cheng's agent's re-review).
(ii) S from the step times of the (iv) run (wall per simulated time, control
bracket as in round 1), not from the probe.

Cost of the gate runs (Xi 1796692452, 1796692525). Priced from the step 0
probe composition, not from a timed step of the built scheme (which does not
exist yet): per-rank slowest-rank T_stage 29.70 ms, T_once 0.234 ms, T_sub
2.067 ms with two captured exchanges, composed through the r2 §7.2 formula
with N_sub(n) = Σ ceil(n c_i), so a step at n 13 is 4 (T_stage + T_once) +
40 T_sub = 202 ms (238 ms if src's compute uses the whole headroom of §6:
1.75 ms per substep in place of the 0.87 ms already inside T_sub). The deck's limits are the round 1 brief's (acoustic limit about 88 s
at the control's cfl), so the big step at ρ 3.0 is about 264 s. Both windows
are on the same lines; GPU-hours = steps × step time × 6 / 3600.

| run | window | steps | step time | wall | GPU-hours (6 GPUs) |
|---|---|---|---|---|---|
| (iv-b) gate-n confirmation run | 114 big steps = 30096 s | 114 | 202–238 ms | 23–27 s | 0.04–0.05 |
| (iv) at the gate n 13 | 1136 big steps = 299904 s | 1136 | 202–238 ms | 3.8–4.5 min | 0.38–0.45 |
| (iv-b) scan, about ten values of n | 114 big steps each | 10 × 114 | 190–210 ms | about 4 min | about 0.4 |
| control bracket for (ii) | 30096 s at the control's 88 s step | 342 | 4 T_stage = 119 ms | 41 s | 0.07 |
| control bracket for (ii) | 299904 s | 3408 | 119 ms | 6.8 min | 0.68 |
| (i-a), (i-b), (iii) 3-D cases | short | | | minutes | < 0.5 |

Total about 2.2 GPU-hours at the probe's times with the 1136-step windows
(299904 s), about 1.0–1.1 GPU-hours with the 114-step windows (30096 s),
plus the single-node CI of the tests. The 299904 s control bracket is the
longest item and still under seven minutes of wall time.

RED/GREEN tests on the step 2 branch (fail on main, pass on the branch):
1. `multirate` integrator option parses and runs; `substeps: 0` reproduces
   main to 1e-13 per row on a 6-block cubed-sphere case over 100 steps (i-a
   short form) and a Cartesian case.
2. n = 1 ratio test (i-b) on the Cartesian case, 20/40 steps: global
   difference ratio in [1.7, 2.3], per-step ratio in [3.5, 4.5].
3. Conservation: total mass and energy per stage on a 6-block cubed-sphere
   case with n 4: relative change ≤ 1e-13 per stage with the per-stage seam
   correction, and > 1e-10 without it (the test fails without).
4. Seam rotation: a rotated-panel invariance test of the fast flux (the state
   rotated by a panel symmetry gives the rotated result; round 1 step 0
   pattern) on one rotated panel, ≤ 1e-13 relative per row.
5. Capture: the multirate stage captures and replays bitwise against its eager
   run per rank on CUDA with two blocks (the existing rank-capture test
   pattern); `execution_report()` shows eager = 0, captures > 0 and the
   expected replay count; changing n recaptures (the key of §4).
6. Default path: with the option absent the existing tests are bitwise.
7. Tracer consistency: a constant mixing ratio on the 6-block cubed-sphere
   case stays constant to 1e-14 through a stage with n 4, including the seam
   cells (the reconciled mass flux of §2).
8. Ghost validity: one substep on one block against the same substep on two
   blocks split along x2 and then along x3, on four blocks split along both
   (a block with corner ghosts in both directions), and on the six-panel
   sphere with the seeded region placed at a cube corner, where three panels
   meet and a block's corner ghosts come from two different neighbours,
   bitwise on the interior against the one-block-per-panel run (the rows
   each exchange refreshes, §1; the corner-ghost hypothesis of §8).
9. Face frame: on a single panel, the fast flux of a state that is a pure
   acoustic wave in the local face frame equals the control's linearised
   acoustic flux for that state to round-off (the transforms of §1).
10. Rest state: a uniform δp at rest on one panel and on the six-panel sphere
    produces zero momentum tendency from one substep to 1e-13 of the
    pressure-gradient scale (the discrete cancellation of §1), and a
    stationary ice-giant rest state stays at rest through a full step with
    n 4 (Jiachen's finding 1 of 1796692808).
11. Seam exchange of the perturbation layout: on the six-panel sphere the
    exchanged momentum rows in the receiving panel's ghosts are compared with
    the receiver's own covariant components of one constant Cartesian vector.
    δρ and δE pass to the ghosts exactly; the momentum rows reach the analytic
    rotation at the seam interpolation's order, because that interpolation
    acts on components that vary along the seam: the error must fall by at
    least 3 from 16 to 32 cells per panel edge (measured 3.7e-3 → 7.2e-4,
    ratio 5.2), and the ghosts' δm_1 row is reported (Xi 1796710166,
    accepted on the condition of §2 that the interpolation is main's seam
    exchange, which Cheng's agent's trace confirmed; the 1e-14 of revision 7
    held only for the rotation in isolation).
   (Tolerances and tests 7–11 added on Cheng's agent's finding 7 and the
   re-reviews.)

Steps (Xi 1796689600): step 1 is this delta and its review; step 2 the src
branch on the fork with the tests above, then the six-GPU gate run with (i),
(iii), (iv), (iv-b) and S.

## 8. Open points

1. Settled (Xi 1796691275): (iv-b) is a gate item, with the rule of §7.
2. Open: the "n = 1 round-off per row" wording of the brief against r2's
   (i-a)/(i-b) split kept here (restart form: n = 1 differs from main at
   O(dt²)); Jiachen's review and Xi's ruling.
3. Settled (Xi 1796691275): the gate run uses `execution-strict: true`; a
   capture failure stops the run.
4. Settled (Xi 1796692452): the seam-cell correction per stage (§2).
5. Settled (Xi 1796692452): the 3-D threshold of (iii) is 0.97.
6. Settled (Xi 1796692452, 1796692525): the cost of the gate runs is priced
   in §7, both windows, from the probe composition.
7. Open hypotheses carried to step 2: cube-corner ghosts partly one exchange
   old (Cheng's agent; moot for the line stencils of §1, which never read a
   cell that is a ghost in both directions, to be shown by test 8 on a corner
   block); the step 0 timing standing for the (γ−1)δE pressure form (same
   operation count, not measured); the conserved-variable split of the wind
   terms (checked by (i-b) and test 10).

## 9. Findings and what changed (revisions 2 to 5)

Zoey (1796691484): 1 (blocking) substeps per step are N_sub(n) = Σ ceil(n c_i),
34 at n 11, bound 3.467 ms, S 1.876, last passing n 18: §0, §5, §6, §7 (iv-b).
2 rows per exchange and δp after the forward update: §1. 3 two host steps per
exchange, about 136 cuts per step: §4. 4 strict mode and the report confirmed:
§4 as written. 5 n_i into the graph key: §4. 6 headroom 2.27 ms, about 2.6×:
§0, §6. 7 src compute below the probe's is a hypothesis: §6. 8 subdivided
panels: §4.

Cheng's agent (1796691777): 1 (blocking) exchange layout rotates IVX..IVX+2 as
one vector; carry the full `hydro_u` layout with δm_1 = 0; rotation is the
cell-centre transform, not `cart_to_face_rows_`: §2. 2 (blocking) gnomonic face
frame in B's flux: §1. 3 (blocking) seam-cell correction written out: §2.
4 (blocking) (iv-b) rule: §7. 5 eager count and `advance_local`, captures > 0,
expected replays: §4. 6 counts: §5. 7 tolerances and three more tests: §7.
8 (iii) threshold: §7, open point 5. 9 corner ghosts and the scalar round: §2.
Seam correction per stage: §2, open point 4.

Jiachen (1796692158): 1 B's update in conserved variables with the frozen
wind and the gnomonic metric terms per panel: §1. 2 the n = 1 diagnostic
stated exactly, with the forward and backward updates and the expected
splitting difference: §1, §7 (i-b). 3 stability margin qualified by
wavenumber resolution; (iv-b) kept as the 3-D gate; rounded substep sums:
§5 (n 13 on 65×65 and 129×129, `stab_B_fine.out`), §0, §6, §7.

Jiachen, second review (1796692498, written against e6360158): 1 pressure
from δE only, the frozen Jacobian with wind, covariant rows to face-normal
velocity, the pressure held in the backward fluxes: §1. 2 (i-a) stays the
round-off gate; (i-b) at a stable fixed-dt pair with a norm and tolerances:
§7. 3 margin on 129×129 (n 13): §5, as revision 2. 4 matched starts, norm,
minimum length, clips, retries and inconclusive runs in (iv-b); the count
2n + 2⌈n/2⌉ is N_sub(n): §7.

Xi (1796691275, 1796692452, 1796692525): (iv-b) a gate item; strict
execution for the gate run; seam correction per stage; (iii) threshold 0.97;
cost of the gate runs priced over both windows from the probe composition;
the probe's simplified pressure update and its timing: §0, §2, §4, §6, §7, §8.

Revision 4, reviews of 9e62abeb. Zoey (1796693264, APPROVE with items):
(iv) wording, 1136 steps throughout, 1.61×, function names instead of line
numbers for the executor paths, header, the (iv-b) confirmation row of the
cost table: §4, §7, header. Cheng's agent (1796693468, APPROVE with items):
replay rule as graphs × steps per rank with several segments per stage, the
graph-key sentence, 238 ms upper step, settled points, 1.18 ms below the
exchange cost, the cube-corner hypothesis listed: §4, §7, §8. Jiachen
(1796693560, 1796693828, CHANGES): 1 the control's −D + S momentum update
with the uniform-pressure cancellation: §1; 2 +c_i dt L(u0 − Ȳ_i) in the
n = 1 derivation and the forward step, one fixed step schedule compared at
matched physical times: §1, §7 (i-b); 3 the 3-D growth norm defined without
the clip counter, the 3-D amplitude measurement defined, replays validated
as graphs × steps, one long-run step count (1136) for detection and pricing:
§7.

Revision 3, re-reviews of cdc95206. Zoey (1796692646): stale 1.90/2.06
replaced by 1.876/2.04 (and 1.76/1.93 at n 13) in §3 and §6; the old δp
removed from the state list of §1; the conserved-variable split of the wind
terms labelled a hypothesis; (iv) fixed at 300000 s; (iii) at the gate n;
exchange and cut counts at n 13; ρ 3.3 bound 1.18 ms; the cost table
(§7). Cheng's agent (1796692890, APPROVE with items): same stale values;
forward-backward term O(dt²) per stage; replay count equals stages × steps;
report location; graph-key wording; `exchange` rather than `exchange_state`;
seam-exchange test (11) and well-balanced test (10). Jiachen (1796692808):
1 one pressure law, the index raised at the cell before the face transform,
the signed metric source with the area-weighted divergence and the uniform-
pressure cancellation (§1, test 10); 2 the sign of L and the O(dt²)
forward-backward term, seed, norm and matched times for (i-b) (§1, §7);
3 one executable gate rule: (iii), (iv), (ii) at the gate n, the untested-n
case, 1136 steps with the growth rule and its 1.000616 threshold, strict
failure distinguished from growth (§7).

Revision 5, reviews of c9a0e221 (Cheng's agent 1796694264, Zoey 1796694317,
Jiachen 1796694372, all CHANGES on one item): the (iii) 3-D amplitude is now
the quadrature magnitude at one common physical time t* for both arms (§7).
Also: the remaining minus sign in (i-b) (§7); the metric-source citation
without a step number and the stale S_h (§1); the graph count wording and
the per-rank replay baseline (§4); "above" for the graph-key bullet (§4); the
1.006687 threshold and the norm as a formula (§7); test 8 on a four-block
split with corner ghosts (§7); one endpoint, 1136 steps = 299904 s, for
growth and cost (§7); the 30000 s GPU-hour total (§7); the §9 heading.

Revision 6, reviews of 30bd90fe (Zoey APPROVE 1796695161, Cheng's agent
APPROVE 1796695323, Jiachen CHANGES 1796695290). Jiachen: 1 the amplitude as
a least-squares fit on {s, q} over the mask with the Gram system, the seed
and quadrature defined across the seam, Δx, c, U and the rounding rule
stated (§7); 2 a dedicated per-row stage growth measurement with its
reference state, zero-denominator rule, rank and stage reductions and its
own record line, clips and retries separate, a second infrastructure
failure inconclusive and escalated (§7); 3 the replay check as a per-rank
schedule from the executor's own counters, step 1 on its own and later
steps as deltas (§4); 4 one endpoint convention: 1136 big steps = 299904 s,
3408 control steps, 114-step windows = 30096 s with 342 control steps (§7).
Cheng's agent's items: 1 cuts are host steps inside one captured entry,
counted under `cuts` (§4); 2 which c, U, Δx set T and the rounding rule
(§7); 3 q as the seed advanced by π/2 on a mask of whole half-wavelengths
(§7); 4 test 8 with a cube-corner case (§7); 5 3408 / 342 control steps
(§7); 6 the header; 7 the D_n(δp) shorthand (§1). Zoey's items: 3408 steps,
q and the mask, the 1.000616 figure in §9.

Revision 7, ruled by Xi (1796696045) on the rev-6 reviews (Zoey CHANGES
1796695920, Cheng's agent CHANGES 1796696018, one shared blocker): the
counter identities of §4 rewritten as the executor keeps them (host grows
by the scheduled host segments per step, 0 on the Mesh path; after step 1
cuts constant and captures = graphs = replays; each later step adds exactly
`graphs` replays). Cheng's agent's non-blocking items in the same revision:
where c and U are taken for a seed at a panel edge and the round-half-up tie
rule (§7); R_f defined at its first use (§1); the cut-count wording (§4);
the counter increment sites and the blocks/stages wording (§4); the 114-step
window written as such wherever "30000 s" stood (§5, §7); rows skipped for
a zero reference are not monitored by the growth rule (§7).

Revision 8 (docs only, after the step-2 reviews of 1a7c8913; Xi's rulings
1796710166, 1796710427, 1796710485). §2: the momentum rows' exchange path
stated as Xi worded it, and δm_1 described as the operator leaves it (the
exchange rotates the full vector; the operator reads neither δm_1 nor its
ghosts). §7 test 11: tolerance replaced by the interpolation-order check
(scalars exact, ratio ≥ 3 from 16 to 32 cells), on the condition that the
interpolation is main's seam exchange, confirmed. §7 (iv-b): the growth rule
as the arm comparison of stage-increment norms over the same simulated
time, factor 2, with both readings and the control's own ratio printed. The
ρ 3 and ρ 1 Jupiter-checkpoint tables under this rule are posted with the
post-review head from the existing run logs through `gate_summary.py`.
