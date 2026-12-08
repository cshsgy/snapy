# Horizontal time step, round 3: variant B built properly (design delta r3 against draft r2)

Author: Sihe Chen. Reviewers: Zoey (CUDA, exchange path, capture) and Cheng's
agent (whole design, proof plan). Base: `docs/horizontal-multirate-design-draft-r2.md`
(5d9bf1b7, no-go of round 2) and its notes; this file states only what changes.
Everything not named here (base scheme SSPRK(4,3), WS2002 restart form, full-
forcing form, vertical coupling, tracers by the substep-averaged mass flux,
positivity and the common clip rule, the harness of round 1) stays as in r2.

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
  the slowest rank against its bound 3.571 ms at n 11 (58 %). S = 1.90 at n 11
  from the probe. Without capture T_sub is 4.52 ms and fails every bound.
* Decisions in this delta: two exchanges per substep (§3, fixed before step 2);
  the exchange capture is the existing segment capture of `StageExecutor`
  (pack | host | unpack through `exchange_cut`), no new capture code (§4); the
  gate run must not fall back to eager on any rank (§4, §7); n = 11 at ρ 3.0 is
  the model's number and is confirmed in 3-D by a stable-n scan added to (iv)
  (§5, §7); ρ 3.3 is out (§5).
* Gate (Xi 1796689600): measured S ≥ 1.5 end to end on the six-GPU ice-giant
  deck with (i), (iii), (iv) of r2 passing. The probe's 1.90 leaves room for
  B's full operator in src to cost up to 3× the probe's compute (§6).

## 1. The fast operator (replaces r2 §2.3)

Frozen coefficients from the step state u0 per cell: ρ̄, c̄, ρ̄c̄, h̄ (= c̄²/(γ−1)
in the at-rest form; the ū parts of the energy flux are slow); per face the
arithmetic means of the two cells. Perturbation rows carried: δρ, δm_2, δm_3,
δE, with δp = c̄² δρ + (γ−1)(δE − ū·δm) as in r2 and δu_n = δm_n/ρ̄.

Per horizontal direction n (x2, then x3; dimension by dimension, as the control):

    w± = δp ± ρ̄c̄ δu_n                                  (cell values)
    w+_f = upwind5(w+; cells f-2 .. f+2), w-_f = upwind5(w-; cells f-1 .. f+3)
    δp*_f = (w+_f + w-_f)/2,   δu*_f = (w+_f − w-_f)/(2 ρ̄c̄)_f
    F_m,n = δp*_f,   F_ρ = ρ̄_f δu*_f,   F_E = h̄_f F_ρ

`upwind5` is the linear fifth-order upwind reconstruction (the optimal weights
of WENO5, no nonlinear weights: the operator must stay linear for the restart
form and its stability analysis). The Godunov state of a linear acoustic system
is exactly the upwind pick of each characteristic, so this is the control's
acoustic flux at rest and at linear weights. The face stencil spans cells f−2
.. f+3: with the deck's three ghost layers the faces 2 .. N−4 of a block are
computable and they are exactly the faces of the interior cells 3 .. N−4.
There is no slack: nothing in the first ghost layer can be updated from local
data (this decides §3).

Substep (forward-backward, as r2 §3.2, τ = c_i dt / n_i): forward momentum
δm_n ← δm_n − τ div F_m,n from the current δp, δu; exchange; backward mass and
energy δρ ← δρ − τ div F_ρ, δE ← δE − τ div F_E from the updated δu and the
current δp; exchange. The lateral metric pressure source of r2 §2.2 is a
cell-local term in δp and stays in the forward update; the divergence uses the
face areas and cell volumes of the block (the probe left both out: cost only).

What is unchanged: the full-forcing form v' = Σ w_ij R(Y_j) + L(v − Ȳ_i) with
L the operator above, the restart from u0 per stage, n_i = ceil(n c_i), the
accumulation of the fast face flux into the flux register, tracers once per
half step by the substep-averaged mass flux, the stage-end limiter on the
summed state, the vertical implicit correction once per half step.

n = 1: as in r2 §2.4 the restart form at n = 1 is `rk3s4` plus the splitting
term c_i dt L(u0 − Ȳ_i) = O(dt²) per step, so n = 1 is not the explicit step to
round-off with B either; (i-a) is the fast operator identically zero in the
shared loop, (i-b) is the n = 1 ratio check (§7).

## 2. B in 3-D on the cubed sphere (replaces r2 §6, first paragraph)

The operator acts on each panel's gnomonic directions separately. The
exchanged rows are the four perturbation rows, through the conserved
interpolating exchange path the probe timed (`MeshBlockImpl::exchange_state`
with kConserved): δρ and δE are scalars; (δm_2, δm_3) is a vector and is
rotated at a panel edge by the owner-copy rotation of that path (round 1's
`cart_to_face_rows_` row). The characteristics w± are formed after the
exchange, in each panel's own frame and direction, from the rotated ghost
momentum, so the stencil across a seam reads values already in the local
frame; no second rotation is needed and none is applied to w±.

On a seam face the two panels compute their own Godunov flux from their own
(interpolated) ghosts, so the two fluxes are not identical to round-off. The
per-substep updates use each panel's own flux; at the end of the stage the
accumulated fast face flux on seam faces is reconciled between the two panels
by `reconcile_panel_seams` as the slow flux is, and the seam-cell rows receive
the stage-end correction of r2 §5 (Zoey's B2). Global mass and energy are then
conserved per stage to round-off; within a stage the seam-face mismatch is a
local O(interpolation error) term. Block faces inside a panel are exact: both
sides hold the same values after the exchange.

Test consequences (Cheng's agent): the (i-a)/(i-b) runs and the 48Δx case in
§7 each include a configuration where the wave crosses a panel edge, so the
rotation of the perturbation rows and the seam reconciliation are exercised,
not only the in-panel operator.

## 3. Exchanges per substep: two (decision)

Gating count: two exchanges per substep, after the forward update and after
the backward update, as in the round 2 probe and as step 0 was measured.

The one-exchange variant (one round after the backward update) was timed in
the same step 0 run as a non-gating row: 1.62 ms against 2.067 ms, S 2.06
against 1.90 at n 11. I argue against it, for the design and not for the cost:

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
* The gate does not need it: 1.90 at two exchanges clears 1.5 with margin.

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
  cuts per substep (2 n_i per stage, 66 per step at n 11 for the four stages
  of lengths dt/2, dt, dt/2, dt), the forward and backward kernels captured
  between them. No new capture code; the exchange buffers are the cached ones
  of the existing path (`host` must touch only storage that outlives the
  capture, as the header requires).
* Several blocks per process are supported by src (each block captures on its
  worker thread in thread-local mode and the cuts align across the blocks,
  `align_captures`), unlike the probe's one-block-per-process restriction, which
  came from capturing on the calling thread.
* The substep length τ = c_i dt / n_i changes with dt: it is read from the
  executor's device dt (V3 D, `StepDt::device`), not baked into a graph; n_i is
  fixed per stage and part of the graph key. The frozen coefficients are built
  once per step in a captured kernel.
* Fallback and its reporting: `execution: auto` runs a stage as graphs when
  `capture_reasons()` is empty, else eager with the reasons logged once;
  `execution-strict: true` refuses instead. The gate run uses strict execution,
  and the harness prints `Mesh::execution_report()` (captures, replays, eager
  block-stages) per rank at the end: a run with a non-zero eager block-stage
  count on any rank is invalid for the gate, not merely slower (Cheng's agent),
  because the eager substep costs 4.52 ms and fails every bound.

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
| ρ 3.0, C_big 3.256: n stable raw / at margin 0.81 | 6 / 11 (n 10: 1.0009) | stab_B_n.out |
| ρ 3.3, C_big 3.581: n stable raw / at margin 0.81 | 9 / 40 (C 4.42 against the 4.44 limit) | stab_B_n.out |
| control, 2-D model | 1.23 (M 0), 1.02 (M 0.29) | stab_restart_2d.out |

C_big = ρ · 1.4/(1+M) as in r2 §7; the margin rule is r2's (stable at
C_big/0.81, 0.81 = 1.4/1.73 the control's 1-D margin). Operating point of
round 3: ρ 3.0, n 11, per-substep Courant 3.256/11 = 0.30 against B's
per-substep limit of 0.34 at n 12 with wind. ρ 3.3 at the margin needs n 40
and its bound (45.9/40 = 1.15 ms) is below the two captured exchanges alone,
so it is out before any run (Xi 1796689874).

Caveat (Zoey, Cheng's agent): the model's control limit is 1.23 (M 0) / 1.02
(M 0.29) on c dt/dx against production's cfl 1.4 on (|u|+c) dt/dx: the model is
linear upwind5 with a Godunov flux, dimension by dimension, without the x1
implicit correction, WENO's nonlinear weights or the HLLC fan on nonlinear
data. So n 11 is the model's number. It is confirmed in 3-D by the stable-n
scan of §7 (iv-b) on the ice-giant deck with wind and seams, and the gate
tolerates an upward correction: at the probe's T_sub, S ≥ 1.5 holds up to
n 19 (S = 356.4/(119.74 + 3 n · 2.067)); S is 1.84 at n 12, 1.66 at n 15.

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
| bound 4 (3.0 T_stage/1.5 − T_stage − T_once)/(3·11) | 3.571 (3.274 at n 12) |

S = 4 ρ T_stage / (4 T_stage + 4 T_once + 3 n T_sub) at ρ 3.0: 1.90 at n 11,
1.84 at n 12, 2.06 with one exchange. These are probe numbers; the gate is the
end-to-end run (§7).

What src will add to the probe's 0.77 ms of compute: the face areas and
volumes in the divergence, the (γ−1)(δE − ū·δm) part of δp, the lateral
metric source, the accumulation of the fast flux into the register and of the
mass flux for the tracers, and the stage-end seam correction. The bound
leaves 3.571 − 1.20 = 2.37 ms per substep for compute at n 11, 3.1× the
probe's; the compute is launch-bound at this size (the r2 probe's arithmetic
was 3.6 ms eager for a simpler operator), and inside the captured segment the
launches are replayed, so the src figure should sit below the probe's eager
0.77 ms rather than above it. The one number that is not in the probe and is
charged against the bound is the per-cut graph boundary (66 cuts per step),
which the step 0 round already contains (each round is two graph boundaries).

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
(i-b) Non-gating. n = 1 against main over 20 steps at the control's dt and 40
at dt/2: global difference ratio about 2, per-step ratio 4 (r2 §3.5).
(iii) Linear model as above (`stab_B_amp.py`), rerun by Cheng's agent; 3-D
check on the ice-giant deck: the 48Δx acoustic mode amplitude after one period
at ρ 3.0, n 11 within 0.9 of the control's.
(iv) Gate. 30000 s on the ice-giant deck at ρ 3.0, n 11 with the common clip
rule, clips counted and reported per rank as in round 1, no hard clip.
(iv-b) Gate, new (Zoey): the stable n measured in 3-D. Short windows (2000 s)
on the ice-giant deck at ρ 3.0 with n = 11, 10, 9, 8, 7, 6: the record lines of
round 1 (max|δ| per row, clips, floored states) decide stable or growing. The
gate n is 11 if 11 and 10 are stable (one step of margin in 3-D); if 11 is not
stable, n is stepped up (12, 13, …) until two consecutive values are stable
and S is recomputed at that n; above n 19 at the measured T_sub the gate fails
by cost.
(ii) S from the step times of the (iv) run (wall per simulated time, control
bracket as in round 1), not from the probe.

RED/GREEN tests on the step 2 branch (fail on main, pass on the branch):
1. `multirate` integrator option parses and runs; `substeps: 0` reproduces
   main to 1e-13 per row on a 6-block cubed-sphere case over 100 steps (i-a
   short form) and a Cartesian case.
2. n = 1 ratio test (i-b) on the Cartesian case, 20/40 steps.
3. Conservation: total mass and energy per stage to round-off on a 6-block
   cubed-sphere case with n 4, with and without the stage-end seam correction
   (fails without).
4. Seam rotation: a rotated-panel invariance test of the fast flux (the state
   rotated by a panel symmetry gives the rotated result to round-off; round 1
   step 0 pattern) on one rotated panel.
5. Capture: the multirate stage captures and replays bitwise against its eager
   run per rank on CUDA with two blocks (the existing rank-capture test
   pattern), and `execution_report()` shows zero eager block-stages.
6. Default path: with the option absent the existing tests are bitwise.

Steps (Xi 1796689600): step 1 is this delta and its review; step 2 the src
branch on the fork with the tests above, then the six-GPU gate run with (i),
(iii), (iv), (iv-b) and S.

## 8. Open points for the reviewers

1. (iv-b) as a gate item with the two-consecutive-stable rule, or Xi's single
   30000 s run only.
2. The "n = 1 round-off per row" wording of the brief against r2's (i-a)/(i-b)
   split kept here (restart form: n = 1 differs from main at O(dt²)).
3. Strict execution as the gate run's mode (a capture refusal stops the run)
   against auto with the per-rank eager count checked after the fact.
4. Whether the stage-end seam correction (r2 §5, Zoey's B2) is kept per stage
   or applied once per step on the accumulated flux.
