**Extend the Cartesian prototype to the cubed sphere with a conservative global acoustic stage solve and block-local line preconditioning.**  
**Use a third-order IMEX-ARK pair and one exact-Jacobian Newton step on the normal path. Check the residual and physical admissibility before accepting.**  
**Make each face owner supply one area-integrated mass, species and energy flux to both cells, including at panel seams.**  
**Use JW06 for correctness at C = 2 and 4, with a dt-halved explicit reference, a day 8/9 check and a perturbed-start ensemble.**  
**On Jupiter, lane D requires >2× net speed-up against captured rk3s4 at its largest stable CFL. Report the best available implicit mode and the eager pair together using one achieved-C definition.**

# Horizontal implicit time stepping — r4

## Changelog

### r3 → r4

Xi designated SHA-256 `87a98886f7766a7e034ef8a67fd51206c2a38aeab90fc520d5e2e147b0517cee` as r3. This revision starts from the working draft `7dbd5c8394d6e61e0fe892b2ab7a87d149100a829f98e54ddaa5d386def6eefa`, which already incorporates the lane D ruling. Cheng’s follow-up notes are from thread timestamp 1796604447.287639. Line numbers below refer to r4.

- **Xi’s speed ruling (`1796604224.069399`) and paired-table request (`1796604238.079929`).** The executive summary (line 5), §1 (lines 101–103) and §4 Jupiter proof (lines 161–178) carry forward the captured rk3s4 gate, the best available implicit mode, and one table for both comparisons on the same deck, CFL sweep and achieved-C definition.
- **Cheng note (a), illustrative gains.** §4 Jupiter proof (line 180) separates input CFL from achieved C and leaves the speed result to measured timesteps and costs.
- **Cheng note (b), converged reference.** §4 JW06 correctness (line 158) lowers the nominal JW06 CFL if it still fails against a converged reference. The rationale is in Decisions (line 215).
- **Cheng note (c), EOS clips.** §4 explicit-control sweep (line 143) disqualifies a Jupiter candidate for hard interior EOS floor clips. The rationale is in Decisions (line 216).
- **Cheng note (d), §4 execution mode.** Linfeng’s same-mode rule is scoped to JW06 correctness (line 145). The Jupiter timing protocol matches the workload and records actual modes (line 165).
- **Cheng note (e), lane D execution mode.** The lane D row and execution note (lines 191 and 195) specify captured-control pass/fail and the eager diagnostic.
- **Reviewer reassignment (`1796604308`).** Pending reviews names Sihe for §§2–3 (line 228).

### Earlier review changes

This revision follows Cheng’s findings 1–7 in `details-11285.md` on r1 (SHA-256 `6a50ed936a1d9bd27e81c5d45015321b747b4e8265e08ca02b501214c9671450`) and Xi’s rulings at thread timestamp `1796603908.420869`.

- **Finding 1, Xi ruling 1** → §4 explicit control. Sweep for the largest stable rk3s4 CFL, starting at 1.4.
- **Finding 2, Xi ruling 2** → §4 JW06 correctness. Add the dt-halved reference, ensemble and deterministic day 8/9 gate.
- **Xi ruling 3** → §4 Jupiter timing and lane D. Apply the >2× speed gate on `jupiter_gcm`.
- **Finding 3, Xi ruling 4** → §4 achieved C. Apply one definition to every arm.
- **Findings 4–7, Xi lane instructions** → lane D notes for scheme 9, the JW06 driver and optimistic resources (4, 5, 7), and lane C for the new cap (6).

Linfeng’s CUDA/seams review (`horizontal-implicit-cuda-seams-review.md` and thread timestamp `1796604068.533639`) adds these edits.

| Finding | Revision |
|---|---|
| 1. Citation wording | §1 limits two-phase interpolating halos to subdivided panels. |
| 2. VIC side effects | §1 and lane B define a separate, fixed linear preconditioner and factor reuse. |
| 3. Ownership and board ordering | §1, §3 and lane A add intra-panel owners, register-free replace for Jacobian products, and a CUDA test for the hypothesized write-after-read hazard. |
| 4. Interpolated ghosts | §1 and lane A define a dedicated one-phase face-neighbor exchange. |
| 5. Stateful metrics | §1 and lane B require immutable per-grid metrics including the inverse cross term. |
| 6. Capture | §1 and lanes C/D specify short graph segments and host cuts. §4 applies common-mode runs to JW06 correctness. |
| 7. Global reductions | §1 and lane B select one reduction on the normal GMRES path and record the measurement and fallback. |
| 8. Line kernel | §1 and lane B distinguish estimated memory from launch utilization and require separate factor/solve kernels. |
| 9. Cost model | §1 and lane D count messages, packing, staging, cuts, retries and slowest-rank time. |
| 10. Retry | Lane C integrates device flags and Krylov abort with the existing global redo decision. |
| Q1 and Q3 | §4 records the JW06/eager answer. §1 gives the measured iteration-budget rule for Schur. |

## Source and starting point

`git ls-remote` confirmed `JiachenLiu-Atmos/snapy:feat/horizontal-implicit` at the expected [e6325b3fb62bf1ae4a9b3c489e44de8d744ae581](https://github.com/JiachenLiu-Atmos/snapy/commit/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581) and upstream `chengcli/snapy:main` at [617d939a1d94d9798cd78da249c7cff334b027c3](https://github.com/chengcli/snapy/commit/617d939a1d94d9798cd78da249c7cff334b027c3). All Snapy code references below are at the feature pin. Xi’s kickoff (thread 1796602838.874569) reports ice-giant acoustic/wind limits of about 88/390 s and channel limits of 3.6/15–30 s, with production `rk3s4` at CFL 1.4. Those are reported values from the thread.

The branch applies a stage-weighted correction to the assembled hydro increment. It sweeps x1, x2, then x3 about the same primitive state, using `theta_x1=1` and `theta=0.55` by default. The vertical VIC requires a full radial column in one MeshBlock and offers 3×3 partial and 5×5 full blocks. It couples vertical gravity and metric-weighted face work to the solve, including the curved-grid potential-energy correction. The horizontal implementation permutes a Cartesian line and its momentum rows into x1 layout. It requires Cartesian geometry and excludes embedded boundaries and passive-scalar transport. A periodic line has a one-block cyclic solve. Nonperiodic internal ends use the existing explicit face flux and zero implicit coupling. The documented Skamarock–Klemp result at C ≤ 4 and θ = 0.55 concerns Cartesian linear-wave phase and amplitude. [Stage weighting][weight] · [VIC sizes/defaults][vic-options] · [Sweep and θ scaling][sweep] · [Vertical gravity/energy][vic-gravity] · [Line topology][line-topology] · [Line layout][line-layout] · [Passive scalars][passive] · [Line-end flux][line-ends] · [Documented validation][sk]

## 1. MeshBlocks and panel edges

### Linear line preconditioner

Use right-preconditioned GMRES on the global stage Jacobian with a block-local x1/x2/x3 ADI sweep. Keep interblock and interdirection terms in the residual and its derivative. The current VIC line call assembles, solves and redistributes on each invocation. Donor clamps and input-dependent failure rollback change its action on a right-hand side, and it updates stage status, meters and correction buffers even when no flux register is passed. [VIC interface][vic-interface] · [Assembly and redistribution][vic-line-passes] · [Donor clamps][donor] · [Rollback and writes][vic-line-writes]

Lane B adds `precondition_direction(dir, r)`. Assemble and factor once per Newton step, then solve against each Krylov right-hand side with those fixed factors and homogeneous corrections at remote endpoints. Use a preconditioner-local status buffer. Exclude redistribution, donor clamps, and writes to stage status, meters, the flux register, `corr_global` or mass correction buffers. Decide factor failures at setup and abort a failed linear solve through lane C’s retry path. Relax the Cartesian guard for this preconditioner only. Use a locally orthogonal approximation if needed while the global operator retains the full metric. Keep standard GMRES with this fixed linear map. If a future variant needs to change the map within a solve, use FGMRES and budget its additional $Z$ basis, estimated by Linfeng at 88–220 MiB per GPU depending on restart length and layout. [Cartesian extent guard][line-topology]

### Face pairing, ownership and CUDA ordering

Use a compact two-state flux in a common physical normal/tangent frame. Match peers and strip reversal, allowing x2/x3 swaps and normal-sign changes. The residual and $Jv$ use a dedicated **one-phase, non-interpolated** exchange of the peer’s first interior row, including faces near cube vertices. Apply the peer’s cell metric to convert covariant momentum to Cartesian components and project both states into the common face frame with cached face operands. Apply the same maps to perturbations. Exchange the owner’s signed flux or derivative in a second round. This uses no interpolation margins. The explicit remainder can use the existing interpolated halos. Their two-phase intra-panel-then-cross-panel path applies only to subdivided panels when using interpolation. [Peer mapping][peer] · [State transforms][state-rot] · [Ghost interpolation][interp] · [Two-phase guard][exchange] · [Face transforms][face-rotation] · [Cached seam operands][seam-cache]

Lane A introduces intra-panel MeshBlock face ownership. Reuse the lower-block-rank owner rule used on panel seams. The current seam path skips same-panel peers and **replaces** the receiver’s strip with the owner’s oriented rows. For $Jv$, replace the receiver’s derivative strip in a register-free buffer. This preserves the single face value and keeps Jacobian products out of the `reconcile.panel` budget monitor, which the current register replacement updates. [Owner selection][owner-rule] · [Oriented receipt][owner-recv] · [Replacement and budget posts][register-replace]

**Untested hypothesis.** A back-to-back seam-board exchange can overwrite the owner’s fixed buffer while a slow receiver still reads it. The current local halo rendezvous uses arrival and completion events. The separate seam-board path synchronizes the posting stream and records the receiving stream for allocator lifetime, while unpacking happens on the receiver stream. Use a ready/consumed event handshake on the new path. Record consumption after the receiver’s final read and wait for it before repacking that slot. Lane A must exercise two back-to-back CUDA exchanges with distinct payloads and a deliberately delayed receiver and compare both results bitwise to the CPU exchange. Use exactly representable test rows so the comparison targets ordering. [Halo events][halo-events] · [Board posting and taking][board] · [Seam packing and host step][owner-send] · [Seam unpacking][owner-recv]

Before lane B relies on face metrics, resolve the stateful `_set_face2_metric` and `_set_face3_metric` TODO. They currently rebind shared tensor members and set the inverse diagonal entries. Precompute immutable face operands per grid, including $g_{23}=\cos\theta$ and $g^{23}=-\cos\theta/\sin^2\theta$ in the normalized horizontal basis, areas, volumes and pressure metric terms. Pass them explicitly to the residual and $Jv$ kernels. Test the inverse metric, concurrent x2/x3 use, uniform pressure and hydrostatic rest. [Metric setters][metric] · [Face projection][project] · [Metric pressure source][metric-src]

### Cost and CUDA execution

Let $p$ be segments per line, $n$ cells per segment, $m$ variables per dense line block, $n_v$ evolved rows per cell (including species), $q$ bytes per value, $\alpha$ latency per message start and $\beta$ seconds per byte. These are operation-count estimates for one line with one segment per rank. Pack lines by peer where the exchange can share a message.

| Method | Estimated flops and communication per line application |
|---|---|
| Pipelined block Thomas | $O(pnm^3)$ aggregate flops. An open line sends $2(p-1)$ directed messages, $O(qm^2)$ bytes forward per link and $O(qm)$ back. Critical path $O(p(\alpha+\beta qm^2))$ plus serial elimination. A loop needs a border solve or low-rank closure. |
| Local elimination plus Schur interface solve | $O(pnm^3)$ interior flops. Parallel cyclic reduction adds $O(p\log p\,m^3)$ aggregate flops and up to $O(p\log p)$ directed messages of $O(qm^2)$ bytes in $O(\log p)$ latency rounds. Include wrap coupling for closed chains. |
| Lagged or overlapping block-local lines | $O(p(n+2h)m^3)$ aggregate flops at overlap width $h$. One refresh sends two directed strips per remote link, $O(qhm)$ bytes per direction per line in one neighbor round. A single lagged sweep leaves interface acoustic error. |
| Global GMRES with block-local lines | No line messages. Factor setup costs $O(nm^3)$ per segment per Newton step and a reused-factor sweep costs $O(nm^2)$ per segment per iteration. The compact Jacobian product has two neighbor rounds with up to $O(qn_v)$ bytes per boundary face per round. Use one global reduction on the normal iteration path. |

Let $L_d$ be local lines of length $n_d$, $N$ local cells, $s$ implicit stages and $k$ typical iterations per stage. Estimate setup work as $O(s\sum_d L_dn_dm^3)$ for one Newton step per stage, and repeated work as $O(sk[\sum_dL_dn_dm^2+Nn_v^2])$ for the line sweeps and a dense bound on compact $Jv$. Basis passes add $O(sk^2Nn_v)$ arithmetic and comparable memory traffic, so measure orthogonalization bandwidth and time separately.

For iteration $j$, use this wall-time model on the slowest rank:

$$
T_{\rm iter}(j)\simeq \max_{\rm rank}\left[
T_{Jv}+T_{\rm prec}+T_{\rm orth}(j)
+\sum_{\ell=1}^{n_{\rm round}}(M_\ell\alpha+\beta B_\ell+T_{{\rm pack},\ell}+T_{{\rm stage},\ell})
+rT_{\rm red}+n_{\rm cut}T_{\rm cut}\right].
$$

$M_\ell$ counts message starts on the critical path and $B_\ell$ counts bytes in round $\ell$. The existing halo sends a message per exchanged variable tensor per peer. Charge that cost wherever it is used, and pack the new multi-row face payloads by peer. Charge pack/rotate/unpack, sign or strip-reversal work, same-process board synchronization, and host staging where it occurs. Gloo expects CPU tensors. The pinned UCX path requires CUDA-enabled commux for direct CUDA tensors. The existing global-sum helper copies device sums to the host, waits for allreduce, then copies back. Model $T_{\rm red}$ with that staging, and reserve $T_{\rm cut}$ for host dispatch and rendezvous overhead beyond the communication already counted, plus graph launch in capture mode. Equal iteration counts across ranks still leave slowest-rank packing and host scheduling on the critical path. Add per-step acoustic and existing timestep reductions and the global redo decision to fixed overhead. Include factor setup, extra Newton solves and rejected attempts in the cost per accepted step. [Per-variable halo][per-var] · [Current packed seam][owner-send] · [Host collective paths][host-comm] · [CUDA UCX requirement][cuda-ucx] · [Staged global sums][global-sum] · [Global CFL][global-dt] · [Redo reduction][redo-reduce]

Use classical Gram–Schmidt with a fused allreduce of $V^Tw$ and $w^Tw$ and the Pythagorean norm on the normal path ($r=1$). Fall back to CGS2 when cancellation makes the norm unreliable. Start with a proposed restart length of 30 and report the actual restart length, extra reductions, residual checks and orthogonality. Linfeng’s plain-Torch GTX 1080 Ti microbenchmark measured about **0.2–0.8 ms** for the fused Gram–Schmidt block and **15–35 μs** of additional host access or staging for the tested Krylov indices $j=2,8,20$ (`CUDA_VISIBLE_DEVICES=1 python -I reduce_bench.py`, review finding 7). These are single-GPU measurements from the review. At an illustrative 15 iterations in each of three implicit stages, Linfeng estimates about 20 ms per step for orthogonalization and 7–23 ms for cuts and barriers at about five cuts per iteration. Multi-rank collective latency and end-to-end Snapy timing remain to be measured.

The pinned CUDA solve launches one thread per line and factors within each solve, with no persistent pivot factors for reuse. It also copies state/RHS to line layout and prepares geometry during the call. Linfeng estimates **0.6–0.9 GiB per GPU** of additional solver storage on an 11 GiB card for FP64 C48/L26 with four blocks per GPU. The isolated per-MeshBlock launch exposes only about **1% of the review device’s resident-thread capacity**, a launch-size estimate. Lane B separates factor from solve, stores pivots and LU, caches geometry and persists line-layout buffers. Batch all local blocks per launch first and compare warp-per-line if utilization remains low. Report measured memory, occupancy and per-sweep kernel time at the real block size. The review did not run the VIC kernel. [CUDA line launcher][cuda-lines] · [Solve dispatch][vic-solve-launch] · [Factor and solve in one pass][line-lu] · [Current layout and geometry temporaries][line-temps]

Capture is a possible follow-on after eager parity. The branch captures exchange work as device segments separated by host cuts for rendezvous, board posting and communicator work. Remote launch and wait can be separate cuts. Use a host-driven loop of short graphs for Krylov. Budget the two neighbor rounds and one normal reduction as host boundaries, plus separate wait cuts and any additional reduction or flux-booking cut. Use fixed-size basis tensors with a column mask and reuse segment identifiers across iterations to avoid one capture per Krylov index. Solve the Hessenberg least-squares problem and test convergence in the reduction’s host cut while the sums are already on the host. Lane C qualifies the two capture paths independently. The pinned allow-list accepts only rk2 and rk3, so lane D needs a recorded, qualified build/configuration that runs rk3s4 in capture for the production control. Use the same benchmark build for both pairs where possible, and qualify the explicit capture path independently of ARK3. The implicit arm uses segmented capture after lane C demonstrates graph/eager parity, and eager until then. Count graph launch and exposed host-cut cost only where incurred, while retaining eager dispatch, communication and synchronization in the eager accounting. [Cut contract][capture-cut] · [Exchange launch and wait][capture-exchange] · [Graph key and staged sum][global-sum] · [Integrator allow-list][graph]

**Linfeng’s Q3 answer and Schur trigger.** Derive the iteration budget from measured cost per accepted step. Define $R_{\Delta t}$ as the measured ratio of mean accepted implicit to control timestep. Use the captured rk3s4 control’s accepted-step cost for $T_{\rm ctrl}$ and the implicit candidate’s actual-mode costs for the production budget. Use the eager pair to diagnose solver cost separately from capture and host-cut costs. A >2× speed-up requires $T_{\rm imp}/T_{\rm ctrl}<R_{\Delta t}/2$, about 1.43 in the illustrative §4 case where the measured timestep ratio is $R_{\Delta t}=4/1.4$. With measured explicit work $T_{\rm explicit}$, fixed overhead $T_{\rm fixed}$ and mean iteration cost $\overline{T}_{\rm iter}$, estimate $k_*=[(R_{\Delta t}/2)T_{\rm ctrl}-T_{\rm explicit}-T_{\rm fixed}]/(s\overline{T}_{\rm iter})$. On decompositions with split panels, trial same-panel Schur if the measured mean iterations per stage exceed $k_*$ or iteration-limit retries consume that budget. A shortfall explained by the mode comparison alone goes to lane C. Linfeng’s suggested flags are about 5% of stages retried after reaching the iteration limit or about 30% of solve time exposed in cuts and allreduce. These are untested thresholds. If latency is the source of the overrun, combine exchanges or profile pipelined GMRES first. Schur adds neighbor rounds. The proposed JW06 layout keeps the same-panel Schur exchanges within a process, so measure multi-rank split panels before extrapolating cost.

## 2. Time integration and positivity

PyHarp’s explicit stage update combines the initial state, previous state and increment. For rk3s4 its $w_2$ weights are $(1/2,1/2,1/6,1/2)$. Snapy uses $w_2\Delta t$ in the VIC operator for integrators with at least three stages, then applies the stage weights in the state combination. [PyHarp 2.8.1 integrator][pyharp] · [Stage correction][weight] · [Stage combination][combine]

For a frozen acoustic mode with $z=\lambda\Delta t$, the corrected recurrence is $y_i=w_{0i}y_n+[w_{1i}+w_{2i}z/(1-\theta w_{2i}z)]y_{i-1}$. Expanding rk3s4 gives $R(z)=1+z+(1/2+4\theta/9)z^2+O(z^3)$. The RK3 quadratic coefficient is $1/2+47\theta/72$. Both fail second order at nonzero θ, including θ = 1/2, so the current method is formally first order on this fixed-grid model. The ADI product adds direction cross-products, relevant at large intervals and for noncommuting panel operators.

Put the compact acoustic pressure, normal mass and enthalpy fluxes, pressure metric terms, and vertical acoustic and balanced gravity terms in the implicit residual $G$. Use $Y_i=B_i+\Delta t\,a^I_{ii}G(Y_i)$, with $B_i$ formed from earlier stage evaluations. Define the explicit residual $F$ as the full spatial residual minus $G$ at the same state. Verify the split preserves rest and that the high-order explicit remainder has a slow spectrum, including at seams. Keep the legacy VIC as the baseline and reuse its line algebra through the separate preconditioner in §1. A vertical correction outside ARK would limit coupled time order.

For common abscissae $c$, order two requires $(b^\sigma)^T1=1$ and $(b^\sigma)^Tc=1/2$ for each partition $\sigma$. Order three adds $(b^\sigma)^T c^2=1/3$ and $(b^\sigma)^TA^\tau c=1/6$ for both partitions $\sigma,\tau$. ARS(2,2,2) satisfies order two with $c=(0,\gamma,1)$, $\gamma=1-1/\sqrt{2}$ and two diagonal solves. Prefer Kennedy–Carpenter ARK3(2)4L[2]SA, with common $c=(0,2\gamma,0.6,1)$, $\gamma\simeq0.435867$, three solves and coupled order three. Both implicit tableaux are L-stable. Keep ARS as the lower-cost comparator. [ARS tableaux][ars] · [ARK3 explicit tableau][ark-e] · [ARK3 implicit tableau][ark-i]

Use predictor $Y_i^{(0)}=B_i+a^I_{ii}\Delta t\,G(B_i)$ for admissible $B_i$, and take one Newton step with the exact derivative $I-a^I_{ii}\Delta t\,G'(Y_i^{(0)})$, including the EOS, pressure work and seam/metric terms. On a smooth fixed-grid problem the predictor has $O(\Delta t^2)$ stage error and exact Newton leaves $O(\Delta t^5)$ residual since the residual Hessian is scaled by $\Delta t$. Use a nondimensionalized $O(\Delta t^4)$ stage residual target in order tests and update with the weighted fluxes. At large C check the true residual and admissibility. Allow a bounded extra Newton solve or reject and halve the global timestep.

| Pure acoustic model estimate | Amplitude at C = 2 | Amplitude at C = 4 |
|---|---:|---:|
| Current `rk3s4` correction, θ = 0.55 | 0.336 | 0.671 |
| ARS(2,2,2) | 0.967 | 0.816 |
| ARK3(2)4L[2]SA | 0.876 | 0.611 |

The table evaluates the recurrence and tableaux at $z=iC$, the centered one-direction acoustic symbol with $\sin(k\Delta x)=1$. The modeled ARK3 phase lag at C = 4 is about 1.10 rad per step. Check oblique and seam-coupled modes with the full split, wind and vertical coupling, followed by sphere wave, rest and nonlinear tests. Lane C applies the global acoustic cap defined in §4 and retains the advective, source and output bounds. The pinned branch substitutes advective bounds for acoustic bounds in implicit directions. [Branch timestep][timestep] · [Global CFL and retry][global-dt]

Require finite stages and updates, positive total and dry density, nonnegative species and EOS-admissible thermal energy. Bound Newton moves to admissible states. For the signed ARK weights, limit the combined correction from an admissible conservative low-order update, with donor budgets across all outgoing faces and one shared limiter per face. Reject globally if admissibility fails. Expect third order where limiting is inactive. Current VIC uses sequential donor availability and the stage EOS limiter can floor density or energy. Count and reject floor interventions in the conservation proof. [VIC donor clamps][donor] · [Stage limiter][combine] · [Floors][floors]

## 3. Mass and energy

The present line solve moves dry gas and species in conservative pairs within each supported line. It updates the cell increment and then reconstructs register transfers by prefix sums. Energy is posted as a face row for lines without physical ends or line gravity, and as a cell amount otherwise. Current panel reconciliation precedes explicit divergence, which precedes VIC. Thus the closed-line mass identity is established in the implementation, while cubed-sphere mass and energy conservation need a shared update path. [Redistribution][donor] · [Face and cell posts][line-posts] · [Panel reconciliation][seam-order] · [Divergence][div-before] · [Correction][weight]

Assign one owner to every shared face, including intra-panel block faces. Send the signed, area-integrated flux after limiting. Use it for both adjacent cell updates and for the register. Lane A adds the intra-panel owner path. The Jacobian applies the same signed replacement in a register-free buffer, leaving budget posts to the physical flux update. For each conserved row, $V_i\Delta U_i=-\Delta t\sum_s\sum_{f\in i}\epsilon_{if}(b_s^E Q_{f,s}^E+b_s^I Q_{f,s}^I)$ plus named sources and boundary terms. Internal fluxes cancel algebraically even with an inexact Newton solve because the accepted increment comes from the weighted fluxes.

Use gas total energy (internal, including composition reference offsets, plus kinetic) with the same normal pressure work as the mass and momentum flux, and audit gas plus discrete gravitational potential energy. At fixed radius on a rigid shell, the existing discrete radial potential functional gives each radial level a common mass weight, so horizontal transfers cancel in the potential budget. In the combined ARK stage, use the same final radial mass flux in the gravity-work term and potential energy budget, including the existing corrected radial potential functional. Require closure to floating-point roundoff after accounting for wall/forcing fluxes and source work in closed dry and moist transport tests. [Energy storage][energy] · [Hydro energy offsets][offset-in] · [Offset restore][offset-out] · [Riemann pressure work][riemann-energy] · [Radial face work][radial-work] · [Discrete corrected potential][pe]

## 4. Global proof plan

### Explicit control on each deck

Use `rk3s4` with horizontal explicit fluxes and x1-only VIC, scheme 9, after qualifying the vertical setup on each deck. Select the largest CFL shown stable with the grid, physics, precision and execution mode of the control. For Jupiter, apply the same sweep candidates, checkpoints and acceptance tests to captured and eager rk3s4, including any bracket refinements. Record the largest passing CFL for each mode and flag any difference. CFL 1.4 is the first production setting to test. Input CFL is a multiplier on the existing timestep bound. Report achieved acoustic C separately. [Scheme 9 and x1 default][vic-options] · [Branch timestep][timestep] · [CFL multiplier][global-dt]

**Proposed CFL sweep.** Compare one-simulated-day runs from the standard initialization and a developed-flow restart, including the JW06 day 8–9 window. Test CFL 1.4 and use each deck’s checked-in CFL as the initial lower-CFL anchor, with rk3s4 in both cases. If 1.4 passes, probe upward in steps of 0.1 until failure. If it fails, step downward in 0.1 increments until a stable result is bracketed. Refine to 0.05 and select the highest passing candidate. Require finite, admissible states without hydro redo or density/energy floors, no growing grid-scale acoustic signal, and agreement with the lower-CFL evolution. Use the day 8/9 field tolerances below for JW06 and a 1% volume-weighted relative RMS limit for pressure and density in the Jupiter sweep. Qualify the selected CFL over the full comparison interval and step down to the next passing candidate if it fails there. Requalify the vertical setup if even the lower-CFL anchor fails. Report the selected CFL and failed brackets. The sweep intervals, increments and Jupiter field tolerances are untested proposals.

**Jupiter EOS-limiter clips.** Keep the deck’s EOS limiter enabled for both sweep modes. Disqualify a candidate CFL if the EOS limiter clips an interior fluid cell to a density, pressure or thermal-energy floor, even if the timestep is accepted by the driver. Record floor clips separately from ghost-only adjustments and species or conservative flux limiting. Those other interventions do not count as hard floor clips, and the sweep’s other rejection criteria still apply. The possibility that these hard clips already occur in production is an untested hypothesis. If no tested Jupiter CFL qualifies, leave the speed gate pending and report the floor statistics. [Jupiter EOS settings][jupiter-eos] · [Conserved floors][floors] · [Primitive floors][primitive-floors]

**Linfeng’s Q1 answer for JW06 correctness only.** JW06 is suitable from the CUDA side. The pinned tests contain FP64 six-versus-24-block bitwise comparisons and FP32 graph/eager comparisons. Run every JW06 correctness arm in the same mode, using eager for this plan. [JW06 device checks][jw06-device]

### Achieved C and implicit cap

For every accepted step, on both decks and in all arms, define $C_n=\Delta t_n\max_{f\in\mathcal H}[\max(c_{s,L}(U^n),c_{s,R}(U^n))/\Delta n_f]$. Here $U^n$ is the cell-centered accepted state at the start of the step and $c_s$ is the EOS adiabatic sound speed returned by `sound_speed` in the fluid rest frame. Use the larger sound speed from the two adjacent interior cells. Use $\Delta n_f=|\hat{\boldsymbol n}_f\cdot(\boldsymbol x_R-\boldsymbol x_L)|$, the physical separation of their Cartesian cell centers projected onto the shared unit face normal. Take the global maximum over all unique x2/x3 faces at every radial level, including same-panel MeshBlock faces and panel seams. Count each shared face once with its owner. Use the actual accepted $\Delta t_n$ after timestep limits, output clipping and retries. Report minimum, median and maximum achieved C and the fraction of steps where the cap binds. [EOS sound speed][sound-speed] · [Hydro timestep sound speed][sound-use]

Lane C computes the same start-state maximum before proposing a step. For implicit trials, cap the step at $C_{\rm target}$ divided by that maximum, with targets 2 and 4, alongside the existing non-acoustic bounds. Report achieved C when other bounds keep an arm below its target.

### JW06 correctness

Use the disturbed Jablonowski–Williamson case in `examples/jw06.yaml` and its analytic jet with a localized wind perturbation. The checked-in deck is a rotating, reflecting C48/L26 shell, with RK3 at CFL 0.5 and vertical implicit off. Use the qualified rk3s4 configuration above for all horizontal-explicit runs. Match grid, precision, physics and diagnostic sampling. The proposed run matrix is one nominal explicit member, one unperturbed dt-halved reference, a four-member perturbed-start explicit ensemble and implicit arms with C caps of 2 and 4. Plan a one-day pilot and 20 simulated days per main run as untested durations. [JW06 deck settings][deck] · [Analytic jet and perturbation][jet]

- **Explicit reference and ensemble.** From the same initial state, split each accepted nominal timestep into two equal rk3s4 steps, including steps clipped to output times. Check admissibility on the half-step schedule. Use the same schedule for the ensemble and shift only the localized wind perturbation center, east, west, north or south by a proposed 0.25° in longitude or latitude, one shift per member. This samples sensitivity to the initial wave disturbance with a fixed background flow. If the half-step schedule fails for a reference member, qualify a finer common schedule and document the change.
- **Deterministic check on days 8 and 9.** At both exact output times, compute volume-weighted latitude/radial profiles of zonal eastward $u$, $T$, and horizontal eddy kinetic energy $K_e=\tfrac12\overline{(u-\bar u)^2+(v-\bar v)^2}$ from physical east and north winds. For each profile, use the volume-weighted RMS difference from the unperturbed half-step reference on common bins. Require RMS errors ≤ 1 m/s for $u$, ≤ 0.5 K for $T$, and ≤ the larger of $1\ \mathrm{m^2\,s^{-2}}$ and 10% of the reference $K_e$ RMS. These are untested acceptance tolerances. Require the nominal explicit control to meet the same thresholds. If it fails, compare the dt/2 and dt/4 references on both days. Use a proposed convergence criterion of at most one quarter of each day 8/9 tolerance, using the dt/4 profiles to set the thresholds. If the references agree to that criterion and the nominal control still fails against dt/4, disqualify that CFL for JW06 correctness and step down through the stable sweep candidates. Use the highest candidate that passes both stability and the day 8/9 check. Regenerate its finer reference and four-member ensemble from its timestep schedule before scoring either implicit arm. If the reference pair does not converge, refine the reference before scoring. If no stable JW06 control passes the deterministic check, leave JW06 correctness unresolved.
- **Late-time ensemble check.** For each field, average the daily profiles over days 10–20 inclusive as a proposed late-time window. Use the same spatially weighted RMS difference from the unperturbed reference mean. Require the implicit distance to be at most 1.25 times the largest of the four explicit ensemble distances, with only roundoff allowance for a collapsed envelope. The factor 1.25 is an untested margin for the small ensemble. Publish the individual distances and field maps. Score the two C targets separately and require both checks for a correctness pass.

### Jupiter speed in lane D

Use the checked-in moist global deck `examples/jupiter_gcm.yaml`. It uses gnomonic-equiangle cubed-sphere geometry with one block per panel, 48×48 horizontal cells per panel and 100 radial cells. The deck specifies RK3 at CFL 0.45 with implicit scheme 9, no cycle limit (`nlim: -1`) and `tlim: 100.e5` s ($10^7$ s). Both timing pairs use rk3s4 controls with x1-only VIC, each at the largest stable CFL found by the common sweep. The production gate uses the captured control under Xi’s ruling at `1796604224.069399`. The C = 2 and C = 4 ARK arms use the same deck resolution, precision, physics and I/O settings. [examples/jupiter_gcm.yaml:55–76][jupiter-grid] · [examples/jupiter_gcm.yaml:103–119][jupiter-run]

Measure wall seconds per simulated day (86,400 s of model time) over identical intervals and hardware, with matched restarts, decomposition and output schedule. Use the same Jupiter deck, §4 CFL sweep, and §4 achieved-C diagnostic for the two pairs. The proposed plan uses three paired one-day windows from common early and developed-flow checkpoints, including active moist flow. Include solver work, communication, synchronization, rejected steps, retries and scheduled I/O in wall time. Report startup separately. Record the requested and actual execution modes, graph replays and any fallback, selected CFL, accepted timestep, achieved C, iterations, peak memory, limiter interventions and per-window timing. Break out the §1 cost terms by mode, including message and cut counts, packing, staging, orthogonalization, reduction, per-sweep kernel time and the slowest rank.

**Lane D results table.** Fill in every row with measured values. Achieved C is min/median/max for the control and implicit arms using the same definition above. The speed-up is the ratio of aggregate control wall seconds per simulated day to implicit wall seconds per simulated day over the same intervals.

| Pair | Implicit C cap | rk3s4 control and selected input CFL | Implicit execution mode used | Achieved C, control / implicit | Wall s/day, control / implicit | Net speed-up and role |
|---|---:|---|---|---|---|---|
| Production | 2 | Captured, largest stable CFL from the common sweep | Segmented capture if qualified, otherwise eager. Record actual mode. | Pending / pending | Pending / pending | Pending, strict >2× gate |
| Production | 4 | Captured, largest stable CFL from the common sweep | Segmented capture if qualified, otherwise eager. Record actual mode. | Pending / pending | Pending / pending | Pending, strict >2× gate |
| Eager diagnostic | 2 | Eager, largest stable CFL from the common sweep | Eager | Pending / pending | Pending / pending | Pending, algorithmic comparison |
| Eager diagnostic | 4 | Eager, largest stable CFL from the common sweep | Eager | Pending / pending | Pending / pending | Pending, algorithmic comparison |

A candidate clears the speed gate only when its production comparison shows **strictly greater than 2×**. It qualifies for the round when that C target also passes JW06 correctness. Confirm captured rk3s4 actually replays in the recorded production build/configuration. If that control is unavailable, the production result stays pending. The eager pair can still be reported.

**How to read the pairs.** If the captured-control comparison misses 2× and the eager pair clears it at comparable achieved timesteps, the gap is capture overhead relative to the captured control. Lane C segmented capture addresses that gap. If segmented capture is already in use, profile its exposed host cuts. The eager pair already demonstrates the solver’s gain. If the modes select different stable CFLs or achieve different timesteps, report those differences and use wall time per accepted step and the §1 cost breakdown before attributing the gap.

**Illustrative timestep gains only.** If the captured control’s measured achieved C were 1.4, with comparable acoustic scales and binding implicit caps, the timestep-only gains at equal per-step cost would be 1.43× and 2.86× for C = 2 and 4. In that example the C = 4 arm could spend less than about 43% more per accepted step than the captured control and still clear 2×. Input CFL 1.4 is the controller setting. Achieved C comes from the face diagnostic above. Compute the actual comparison from accepted timestep ratios and mode-specific wall costs.

## Proposed lanes

Start after the design ruling, with Cheng’s stated priority for #406 review fixes (kickoff reply 1796602858.911679).

| Lane and deliverable PR | Acceptance tests | Dependencies and CUDA |
|---|---|---|
| **A. Geometry and shared faces.** PR for new intra-panel owners, one-phase face-neighbor exchange, and register-free owner replacement for $Jv$. | Face matching, signs/reversal, shared scalar amounts, unchanged physical budgets during $Jv$, and the delayed-receiver CUDA bitwise test against CPU. | First. Implement the board ready/consumed event handshake. Test local-stream and remote-rank exchanges. |
| **B. Acoustic operator and solver.** PR for the compact residual, exact $Jv$, immutable face operands and fixed linear `precondition_direction`. | Derivative and superposition checks, an assembled small-grid reference, seam modes at C = 2/4, concurrent x2/x3 metric access and unchanged register/meter state during preconditioning. | Uses A. Cache geometry, split factor/solve, batch local-block lines, and profile occupancy, per-sweep time and memory. Verify the one-reduction normal path and CGS2 fallback. |
| **C. ARK, conservation and admissibility.** PR for stage scheduling, shared C diagnostic and cap, weighted fluxes, and device retry flags. | Temporal order, hydrostatic rest, mass/energy closure, scarce tracer on both seam types, achieved C across ranks and retry, and rollback on forced Krylov exhaustion. | Integrated tests use A/B. Qualify captured rk3s4 for the production control independently. Add ARK3 segmented capture with a host Krylov loop and graph/eager parity to make it available for the implicit timing arm. |
| **D. Global demonstration.** PR for the distributed JW06 driver, both deck controls, diagnostics and quantitative comparisons. | Qualified CFL on each deck, JW06 correctness at C = 2/4, and one Jupiter timing table for the production gate and eager diagnostic with §1 cost breakdown. | Uses A–C. Match GPU allocation across arms. Use captured rk3s4 for the Jupiter gate, and record the implicit mode. Profile on the slowest rank. |

**Lane C retry details.** Keep residual and admissibility checks in device flags. A Krylov abort at the iteration limit follows the same flag path. Agree across ranks at a planned Krylov host cut before any rank skips a collective. Carry the flag into the host decision that uses the current redo reduction. Reuse the global MAX and rollback path, with no new cut for retry flags and no per-block exception inside capture. VIC already combines its status on device and copies it to the host for failure reporting. Test a failure on one rank to ensure that all blocks stop consistently, restore the step and remove rejected budget entries. [VIC device status][device-status] · [VIC failure report][failure-report] · [Redo reduction][redo-reduce] · [Mesh rollback][mesh-rollback]

**Lane D execution notes.** Cite the benchmark build(s) and capture settings, verify the control’s graph replays, and keep the workload and diagnostics matched. Record a missing production control as a benchmark dependency. Qualifying ARK3 capture improves the implicit arm’s available mode. The eager pair remains the algorithmic diagnostic.

**Lane notes from Cheng’s review**

- **D, finding 4 — JW06 vertical control.** Scheme 9 stability on JW06 is unverified. Qualify x1-only scheme 9 before interpreting the CFL sweep or dt-halving comparison. The checked-in JW06 run uses scheme 0. If scheme 9 fails at low CFL, diagnose the vertical failure and qualify a matched vertical setup before resuming. [examples/jw06.yaml:22][deck]
- **D, finding 5 — JW06 driver.** The current driver selects one device and hard-codes three stages. Use rank-local device placement and enumerate the configured stage schedule for rk3s4 and ARK. Test acceptance, rollback, output times and rank/decomposition equivalence. [examples/jw06.py:73–121][driver] · [examples/jw06.py:144–175][driver-loop]
- **C, finding 6 — acoustic cap.** Implement the §4 face-based reduction and cap, which the pinned branch lacks. Verify identical spacing and EOS inputs in all arms, including at seams. Exercise cap-bound, advection-bound and output-clipped steps, including a global retry. [Branch timestep][timestep] · [Global CFL and retry][global-dt]
- **D, finding 7 — resources.** The r1 estimate of roughly 0.14–2.25 node-hours for three 20-day C48/L26 arms was optimistic. Budget separately for the added JW06 references, CFL sweeps and deeper L100 Jupiter deck. Keep the r1 JW06 starting-layout estimate of a 2×2 block split per panel on six GPUs with full radial columns. Pilot both decks, measure wall seconds per simulated day and peak memory, and extrapolate GPU-hours as the sum of GPU count × simulated days × wall seconds per simulated day ÷ 3,600. Include the sweeps, reference/restart preparation and repeats.

## Decisions and reasons

- Use a rigid, conforming cubed sphere with full radial columns and FP64 first. This isolates the seam and time-integration errors and gives a reference for later precision work. Start with dry global dynamics and use targeted moist transport tests to expose constituent budget failures.
- Use compact paired-face coupling and a fixed linear line preconditioner inside standard GMRES. This preserves the Arnoldi relation, keeps approximate factorization out of the stage equations, and avoids allocating the FGMRES $Z$ basis on the main path.
- Use lower-block-rank ownership for both seam types and register-free replacement for $Jv$. Use the first interior row, packed by peer, to avoid interpolated ghost dependence and unnecessary message starts. A consumed event makes the lifetime of a reused board buffer explicit, including when a recipient falls behind.
- Cache immutable per-grid face and line geometry for concurrent directions. Start by batching all local lines because it increases the launched work while retaining the existing per-line algebra. Profile warp-per-line if the first design leaves low utilization.
- Use one-reduction CGS with a norm safeguard and a proposed restart length of 30. This limits collective latency and basis memory while allowing reorthogonalization. Use fixed-shape capture segments if qualified. Use the common eager mode for JW06 correctness. For Jupiter, Xi’s production gate uses captured rk3s4 and the best available implicit mode, with the eager pair reported to isolate the solver’s gain.
- Choose ARK3 as the target, ARK2 as a cost comparator and the present ADI as a Cartesian reference. Solve the full fast stage and use an exact derivative with residual-based retry to preserve coupled order while limiting Newton cost.
- Use owner-produced integrated face fluxes and the existing discrete gravity energy budget. This gives a single balance for the integrator, limiter and diagnostics across both seam types.
- Use JW06 for reproducible eddy development and Jupiter for representative moist global timing, per Xi’s ruling. Qualify the best explicit CFL separately on each deck.
- Use paired shifts of the JW06 disturbance to sample late-time sensitivity with a small ensemble. Use day 8/9 errors in physical units and a dt-halved nominal run to check deterministic evolution before scoring late-time means.
- Require a JW06 nominal control to pass the day 8/9 test against a converged reference, stepping down the CFL if needed. A stable but inaccurate control cannot qualify the correctness comparison. Use the largest stability-qualified control on Jupiter’s independent timing sweep.
- Count hard interior Jupiter EOS floor clips as a failed CFL qualification. Retaining the deck’s limiter preserves the production configuration, while counting actual floor interventions keeps it from masking a CFL-dependent admissibility failure.
- Use the EOS acoustic speed and shared physical face-normal spacing for both the achieved-C diagnostic and the cap. This makes the timestep ratios comparable across integrators and panel bases.

## Questions for reviewers

- Are the proposed JW06 day 8/9 tolerances and perturbation magnitude suitable for the round, and which developed Jupiter checkpoints should qualify the CFL and timing windows?
- Which compact acoustic split best preserves the chosen hydrostatic/reference state and removes the high-order spatial operator’s fast spectrum from the explicit remainder?
- Does the pilot show iteration-limited solves on a split-panel layout under the §1 budget, and does same-panel Schur recover enough time after its added exchanges?
- Confirm the corrected potential-energy and forcing budget to audit in the combined x1/horizontal path. Which moist EOS and depletion cases should qualify the first opt-in version?

## Pending reviews

- **Sihe:** sections 2–3, time integration and conservation. Findings pending (Xi’s reassignment at `1796604308`).

[weight]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L1387-L1428
[vic-options]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_hydro.hpp#L28-L69
[sweep]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro.cpp#L469-L523
[vic-gravity]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_hydro.cpp#L494-L510
[line-topology]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L75-L121
[line-layout]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L26-L59
[passive]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro.cpp#L439-L445
[line-ends]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L245-L263
[sk]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/docs/api/implicit.rst#L76-L105
[vic-interface]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_hydro.hpp#L103-L132
[peer]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/exchange.cpp#L151-L170
[exchange]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/meshblock_exchange.cpp#L47-L72
[state-rot]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/cubed_sphere_layout.cpp#L185-L210
[interp]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/cubed_sphere_layout.cpp#L777-L802
[metric]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/gnomonic_equiangle.cpp#L339-L366
[project]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/gnomonic_equiangle.cpp#L443-L519
[metric-src]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/gnomonic_equiangle.cpp#L537-L597
[owner-rule]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/seam_register.cpp#L44-L60
[owner-recv]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/seam_register.cpp#L194-L235
[pyharp]: https://github.com/chengcli/pyharp/blob/d8e275de3d9652e4cb47257ff9b7835cf524b4a2/src/integrator/integrator.cpp#L35-L83
[combine]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/meshblock_advance.cpp#L370-L391
[ars]: https://doi.org/10.1016/S0168-9274(97)00056-1
[ark-e]: https://github.com/LLNL/sundials/blob/v7.3.0/src/arkode/arkode_butcher_erk.def#L215-L239
[ark-i]: https://github.com/LLNL/sundials/blob/v7.3.0/src/arkode/arkode_butcher_dirk.def#L245-L272
[timestep]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro.cpp#L331-L358
[global-dt]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/meshblock_advance.cpp#L71-L82
[donor]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/vic_redistribute_impl.h#L53-L90
[floors]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/eos/equation_of_state.cpp#L339-L365
[line-posts]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L387-L445
[seam-order]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L1072-L1087
[div-before]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L1164-L1218
[energy]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/eos/moist_base.hpp#L23-L30
[offset-in]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro.cpp#L448-L460
[offset-out]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro.cpp#L540-L545
[riemann-energy]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/riemann/riemann_kernels.h#L145-L163
[radial-work]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L347-L395
[pe]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/gravity_work.hpp#L210-L224
[deck]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jw06.yaml#L1-L25
[jet]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jw06.py#L45-L69
[driver]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jw06.py#L72-L121
[driver-loop]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jw06.py#L144-L175
[jupiter-grid]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jupiter_gcm.yaml#L55-L76
[jupiter-run]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jupiter_gcm.yaml#L103-L119
[sound-speed]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/eos/equation_of_state.cpp#L228-L268
[sound-use]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro.cpp#L317-L320
[graph]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/stage_executor.cpp#L701-L710
[vic-line-passes]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L318-L324
[vic-line-writes]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L338-L390
[face-rotation]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/coord_rotation.cpp#L72-L103
[seam-cache]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/seam_register.cpp#L113-L141
[register-replace]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/flux_register.cpp#L624-L652
[halo-events]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/layout.cpp#L459-L520
[board]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/layout.cpp#L974-L1018
[owner-send]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/seam_register.cpp#L144-L173
[per-var]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/layout.cpp#L730-L742
[host-comm]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/process_group.cpp#L149-L196
[cuda-ucx]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/layout/process_group.cpp#L59-L68
[global-sum]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/stage_executor.cpp#L30-L54
[redo-reduce]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/meshblock_redo.cpp#L191-L221
[cuda-lines]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_dispatch.cu#L19-L35
[line-lu]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/forward_sweep_impl.h#L76-L128
[line-temps]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_line.cpp#L214-L274
[capture-cut]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/exchange_cut.hpp#L11-L42
[capture-exchange]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/meshblock_exchange.cpp#L89-L142
[jw06-device]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/tests/test_jw06.py#L97-L113
[device-status]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_hydro.cpp#L281-L318
[failure-report]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/implicit_hydro.cpp#L354-L376
[mesh-rollback]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/mesh.cpp#L506-L541
[vic-solve-launch]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/implicit/vic_kernels.h#L337-L355
[jupiter-eos]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jupiter_gcm.yaml#L78-L85
[primitive-floors]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/eos/equation_of_state.cpp#L481-L506
