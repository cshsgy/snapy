**Extend the Cartesian prototype to the cubed sphere with a conservative global acoustic stage solve and block-local line preconditioning.**  
**Keep C = 4 as the target for third-order IMEX-ARK with a high-order acoustic Jacobian action. Check the relative stage residual and physical admissibility before accepting.**  
**Make each face owner supply one area-integrated mass, species and energy flux to both cells, including at panel seams.**  
**Use JW06 for correctness at C = 2 and 4, with a refined explicit reference, a day 8/9 check and a perturbed-start ensemble.**  
**On Jupiter, lane D requires >2× net speed-up against captured rk3s4 at its largest stable CFL. Report the best available implicit mode and the eager pair together using one achieved-C definition.**

# Horizontal implicit time stepping — r5

## Changelog

### r4 → r5

Based on r4 (SHA-256 `17fd862348edc099100d4d3efa143728c7bf9fe45d937681673be2cf7386f495`) and Xi’s ruling at thread timestamp `1796605809.229289`. The line references in this section point to r5. Cheng’s six notes are numbered in the order listed at `1796605074`. The earlier review entries retain their historical line numbers.

| Review item | r5 change and location |
|---|---|
| Sihe 1 / Q2, Xi’s ruling | High-order WENO5/HLLC acoustic split and centered FD, with the compact operator reserved for line preconditioning (§§1–2, lines 86, 140–142). Reported compact/high-order stability, ARS removal and lane B coupled amplification gate (lines 146–148 and 229). Cost and exchange changes in §1 (lines 92, 111). |
| Sihe 7 | Column-independent volume ratio for the corrected potential energy (§3, line 169). |
| Sihe 9 | Relative Newton residual and proof retries (§2, line 152, and §4, line 205). |
| Sihe 10 | Stage guard, negative coefficients and non-monotone stage source times (§2, lines 150 and 154). |
| Sihe 11 | Resolved-mode amplitudes and phase errors (§2, lines 156–159). |
| Sihe 12 | Radial face work and corrected potential energy from the weighted x1 flux sum (§3, line 171). |
| Sihe 13 | Shared-weight order conditions (§2, line 150). |
| Sihe Q4 | Dry, moist with offsets, then JW06 columns at C = 2 and 4 before sphere work (§3, line 173). |
| Linfeng 1 | Batch rendezvous and per-sweep synchronization/cut cost (line 233). |
| Linfeng 2 | Dedicated ARK redo cause with global rollback (line 235). |
| Linfeng 3 | Split-panel ownership and same-panel Schur apply to JW06’s 2×2 proof layout (line 237). |
| Linfeng 4 | Existing seam-reconcile hazard remains a separate untested hypothesis (line 239). |
| Linfeng 5 | Bitwise graph/eager Jupiter test for captured rk3s4 qualification (line 241). |
| Cheng 1 | Historical r4 changelog replaces ambiguous letters with descriptive labels (lines 43–47). |
| Cheng 2 | JW06 uses the regenerated dt/4 reference and matching ensemble after a step-down (§4, line 198). |
| Cheng 3 | Best implicit mode is the faster qualified one on the same windows (§1, line 128, and §4, line 205). |
| Cheng 4 | Interior floor scope and failed anchor-CFL handling in the sweep (§4, lines 181–183). |
| Cheng 5 | Lane C owns the interior clip counter. Lane D reports counts at every tested CFL including 1.4 (lines 183 and 245). |
| Cheng 6 | Capture overhead as a hypothesis (§4, line 218). |
| Xi’s review handoff | Linfeng re-checks the new lane B device work. Sihe re-checks §2/lane B, Linfeng and Cheng’s agent delta-check, and Xi splits lanes after three approvals (lines 243 and 278). |

### r3 → r4

Xi designated SHA-256 `87a98886f7766a7e034ef8a67fd51206c2a38aeab90fc520d5e2e147b0517cee` as r3. This revision starts from the working draft `7dbd5c8394d6e61e0fe892b2ab7a87d149100a829f98e54ddaa5d386def6eefa`, which already incorporates the lane D ruling. Cheng’s follow-up notes are from thread timestamp 1796604447.287639. The line numbers in this historical section refer to r4.

- **Xi’s speed ruling (`1796604224.069399`) and paired-table request (`1796604238.079929`).** The executive summary (line 5), §1 (lines 101–103) and §4 Jupiter proof (lines 161–178) carry forward the captured rk3s4 gate, the best available implicit mode, and one table for both comparisons on the same deck, CFL sweep and achieved-C definition.
- **Cheng’s earlier note on illustrative gains.** §4 Jupiter proof (line 180) separates input CFL from achieved C and leaves the speed result to measured timesteps and costs.
- **Cheng’s earlier note on the converged reference.** §4 JW06 correctness (line 158) lowers the nominal JW06 CFL if it still fails against a converged reference. The rationale is in Decisions (line 215).
- **Cheng’s earlier note on EOS clips.** §4 explicit-control sweep (line 143) disqualifies a Jupiter candidate for hard interior EOS floor clips. The rationale is in Decisions (line 216).
- **Cheng’s earlier note on the §4 execution mode.** Linfeng’s same-mode rule is scoped to JW06 correctness (line 145). The Jupiter timing protocol matches the workload and records actual modes (line 165).
- **Cheng’s earlier note on the lane D execution mode.** The lane D row and execution note (lines 191 and 195) specify captured-control pass/fail and the eager diagnostic.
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

Use right-preconditioned GMRES on the high-order acoustic stage operator in §2. The compact two-point acoustic stencil is used only in the block-local x1/x2/x3 ADI preconditioner. Keep interblock and interdirection terms in the residual and its derivative. The current VIC line call assembles, solves and redistributes on each invocation. Donor clamps and input-dependent failure rollback change its action on a right-hand side, and it updates stage status, meters and correction buffers even when no flux register is passed. [VIC interface][vic-interface] · [Assembly and redistribution][vic-line-passes] · [Donor clamps][donor] · [Rollback and writes][vic-line-writes]

Lane B adds `precondition_direction(dir, r)`. Assemble and factor once per Newton step, then solve against each Krylov right-hand side with those fixed factors and homogeneous corrections at remote endpoints. Use a preconditioner-local status buffer. Exclude redistribution, donor clamps, and writes to stage status, meters, the flux register, `corr_global` or mass correction buffers. Decide factor failures at setup and abort a failed linear solve through lane C’s retry path. Relax the Cartesian guard for this preconditioner only. Use a locally orthogonal approximation if needed while the global operator retains the full metric. Keep standard GMRES with this fixed linear map. If a future variant needs to change the map within a solve, use FGMRES and budget its additional $Z$ basis, estimated by Linfeng at 88–220 MiB per GPU depending on restart length and layout. [Cartesian extent guard][line-topology]

### Face pairing, ownership and CUDA ordering

The global residual and its $Jv$ follow the **same high-order stencil and face-state exchange** as the WENO5/HLLC operator in §2. For each finite-difference probe, provide the full reconstruction halo, panel interpolation where used by the pinned numerical flux, and the reconstructed face states. Reuse the peer side, strip reversal and x2/x3 swap, with normal sign and cached transformations into a shared physical face frame. The face owner evaluates the two probe fluxes and sends one signed derivative strip for the register-free divergence. Co-pack probe halos or face states where the schedule permits. Interpolating halos have the existing intra-panel-then-cross-panel phase split on subdivided panels. A one-row, non-interpolated exchange cannot supply the high-order flux, and the block-local compact preconditioner closes its own endpoints. [Peer mapping][peer] · [Hydro reconstruction and reconstructed face exchange][high-face-exchange] · [Explicit face solve and seam reconciliation][high-face-solve] · [State transforms][state-rot] · [Ghost interpolation][interp] · [Two-phase guard][exchange] · [Face transforms][face-rotation] · [Cached seam operands][seam-cache]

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
| Global GMRES with block-local lines | No line messages. Factor setup costs $O(nm^3)$ per segment per Newton step and a reused-factor sweep costs $O(nm^2)$ per segment per iteration. A high-order $Jv$ needs the reconstruction halo, panel face-state exchanges and one owner derivative replacement. Two FD probes can share packed rounds, with both payloads counted. Use one global reduction on the normal iteration path. |

Let $L_d$ be local lines of length $n_d$, $N$ local cells, $s$ implicit stages and $k$ typical iterations per stage. Estimate setup work as $O(s\sum_d L_dn_dm^3)$ for one Newton step per stage, and repeated work as $O(sk[\sum_d L_dn_dm^2+2W_{\rm flux}+W_{\rm ac}])$, where $W_{\rm flux}$ is one high-order reconstruction/HLLC sweep over the local directions and $W_{\rm ac}$ is the difference, acoustic projection and divergence work. Persistent probe, halo and face-state buffers add memory traffic and storage. Re-estimate memory on both proof layouts. Basis passes add $O(sk^2Nn_v)$ arithmetic and comparable memory traffic, so measure orthogonalization bandwidth and time separately.

For iteration $j$, use this wall-time model on the slowest rank:

$$
T_{\rm iter}(j)\simeq \max_{\rm rank}\left[
T_{Jv}+T_{\rm prec}+T_{\rm orth}(j)
+\sum_{\ell=1}^{n_{\rm round}}(M_\ell\alpha+\beta B_\ell+T_{{\rm pack},\ell}+T_{{\rm stage},\ell})
+rT_{\rm red}+n_{\rm cut}T_{\rm cut}\right].
$$

$M_\ell$ counts message starts on the critical path and $B_\ell$ counts bytes in round $\ell$. The existing halo sends a message per exchanged variable tensor per peer. Charge that cost wherever it is used, and pack the new multi-row payloads by peer. Count the full halo width, tangential margins and both perturbations. Measure $n_{\rm round}$ separately on subdivided and single-block panels. Charge pack/rotate/unpack, sign or strip-reversal work, same-process board synchronization, and host staging where it occurs. Gloo expects CPU tensors. The pinned UCX path requires CUDA-enabled commux for direct CUDA tensors. The existing global-sum helper copies device sums to the host, waits for allreduce, then copies back. Model $T_{\rm red}$ with that staging, and reserve $T_{\rm cut}$ for host dispatch and rendezvous overhead beyond the communication already counted, plus graph launch in capture mode. Equal iteration counts across ranks still leave slowest-rank packing and host scheduling on the critical path. Add per-step acoustic and existing timestep reductions and the global redo decision to fixed overhead. Include factor setup, extra Newton solves and rejected attempts in the cost per accepted step. [Per-variable halo][per-var] · [Current packed seam][owner-send] · [Host collective paths][host-comm] · [CUDA UCX requirement][cuda-ucx] · [Staged global sums][global-sum] · [Global CFL][global-dt] · [Redo reduction][redo-reduce]

Use classical Gram–Schmidt with a fused allreduce of $V^Tw$ and $w^Tw$ and the Pythagorean norm on the normal path ($r=1$). Fall back to CGS2 when cancellation makes the norm unreliable. Start with a proposed restart length of 30 and report the actual restart length, extra reductions, residual checks and orthogonality. Linfeng’s plain-Torch GTX 1080 Ti microbenchmark measured about **0.2–0.8 ms** for the fused Gram–Schmidt block and **15–35 μs** of additional host access or staging for the tested Krylov indices $j=2,8,20$ (`CUDA_VISIBLE_DEVICES=1 python -I reduce_bench.py`, review finding 7). These are single-GPU measurements from the review. At an illustrative 15 iterations in each of three implicit stages, Linfeng estimates about 20 ms per step for orthogonalization and 7–23 ms for cuts and barriers at about five cuts per iteration. Multi-rank collective latency and end-to-end Snapy timing remain to be measured.

The pinned CUDA solve launches one thread per line and factors within each solve, with no persistent pivot factors for reuse. It also copies state/RHS to line layout and prepares geometry during the call. Linfeng’s r4 estimate of **0.6–0.9 GiB per GPU** on an 11 GiB card assumed the compact-Jacobian design at FP64 C48/L26 and four blocks per GPU. Use it as a planning baseline and re-budget the high-order probe, halo and face-state buffers. The isolated per-MeshBlock launch exposes only about **1% of the review device’s resident-thread capacity**, a launch-size estimate. Lane B separates factor from solve, stores pivots and LU, caches geometry and persists line-layout buffers. Batch all local blocks per launch first and compare warp-per-line if utilization remains low. Include a local worker rendezvous per batched sweep and charge its synchronization or graph cut to the iteration cost. Report measured memory, occupancy and per-sweep kernel time at the real block size. The review did not run the VIC kernel. [CUDA line launcher][cuda-lines] · [Solve dispatch][vic-solve-launch] · [Factor and solve in one pass][line-lu] · [Current layout and geometry temporaries][line-temps]

Capture is a possible follow-on after eager parity. The branch captures exchange work as device segments separated by host cuts for rendezvous, board posting and communicator work. Remote launch and wait can be separate cuts. Use a host-driven loop of short graphs for Krylov. Budget host boundaries for the full halo and reconstructed-face exchanges, owner replacement, the normal reduction and the local line-batching rendezvous. Include separate wait cuts and extra reductions when used. Use fixed-size basis tensors with a column mask and reuse segment identifiers across iterations to avoid one capture per Krylov index. Solve the Hessenberg least-squares problem and test convergence in the reduction’s host cut while the sums are already on the host. Lane C qualifies the two capture paths independently. The pinned allow-list accepts only rk2 and rk3, so lane D needs a recorded, qualified build/configuration that runs rk3s4 in capture for the production control. Use the same benchmark build for both pairs where possible. Qualify the captured rk3s4 control independently of ARK3 with a bitwise graph/eager test on the proposed Jupiter configuration, including verified replay. The implicit arm uses the faster qualified mode by measured wall seconds per simulated day on the matched Jupiter timing windows. Eager is available first. Segmented capture is eligible once lane C demonstrates graph/eager parity. Count graph launch and exposed host-cut cost only where incurred, while retaining eager dispatch, communication and synchronization in the eager accounting. [Cut contract][capture-cut] · [Exchange launch and wait][capture-exchange] · [Graph key and staged sum][global-sum] · [Integrator allow-list][graph]

**Linfeng’s Q3 answer and Schur trigger.** Derive the iteration budget from measured cost per accepted step. Define $R_{\Delta t}$ as the measured ratio of mean accepted implicit to control timestep. Use the captured rk3s4 control’s accepted-step cost for $T_{\rm ctrl}$ and the implicit candidate’s faster qualified mode costs for the production budget. Use the eager pair to diagnose solver cost separately from capture and host-cut costs. A >2× speed-up requires $T_{\rm imp}/T_{\rm ctrl}<R_{\Delta t}/2$, about 1.43 in the illustrative §4 case where the measured timestep ratio is $R_{\Delta t}=4/1.4$. With measured explicit work $T_{\rm explicit}$, fixed overhead $T_{\rm fixed}$ and mean iteration cost $\overline{T}_{\rm iter}$, estimate $k_*=[(R_{\Delta t}/2)T_{\rm ctrl}-T_{\rm explicit}-T_{\rm fixed}]/(s\overline{T}_{\rm iter})$. On decompositions with split panels, trial same-panel Schur if the measured mean iterations per stage exceed $k_*$ or iteration-limit retries consume that budget. A shortfall explained by the mode comparison alone goes to lane C. Linfeng’s suggested flags are about 5% of stages retried after reaching the iteration limit or about 30% of solve time exposed in cuts and allreduce. These are untested thresholds. If latency is the source of the overrun, combine exchanges or profile pipelined GMRES first. Schur adds neighbor rounds. The proposed JW06 layout keeps the same-panel Schur exchanges within a process, so measure multi-rank split panels before extrapolating cost.

## 2. Time integration and positivity

PyHarp’s explicit stage update combines the initial state, previous state and increment. For rk3s4 its $w_2$ weights are $(1/2,1/2,1/6,1/2)$. Snapy uses $w_2\Delta t$ in the VIC operator for integrators with at least three stages, then applies the stage weights in the state combination. [PyHarp 2.8.1 integrator][pyharp] · [Stage correction][weight] · [Stage combination][combine]

For a frozen acoustic mode with $z=\lambda\Delta t$, the corrected recurrence is $y_i=w_{0i}y_n+[w_{1i}+w_{2i}z/(1-\theta w_{2i}z)]y_{i-1}$. Expanding rk3s4 gives $R(z)=1+z+(1/2+4\theta/9)z^2+O(z^3)$. The RK3 quadratic coefficient is $1/2+47\theta/72$. Both fail second order at nonzero θ, including θ = 1/2, so the current method is formally first order on this fixed-grid model. The ADI product adds direction cross-products, relevant at large intervals and for noncommuting panel operators.

### High-order acoustic split

Keep C = 4 and use Kennedy–Carpenter ARK3(2)4L[2]SA. At the start of each step attempt freeze a reference $\bar U$ and acoustic projectors for the fast sound modes: density, physical normal momentum and pressure/enthalpy perturbations, with composition carried consistently. At each face, take the acoustic part of the **linearised high-order numerical flux**. In notation, $\mathcal Q_{f,n}^{I}(Y)=P_{f,\mathrm{ac}}\,D\mathcal Q^{\rm WENO5/HLLC}_f(\bar U)[P_{\mathrm{ac}}(Y-\bar U)]$, where the frozen cell and face projections select the acoustic perturbations and flux rows. The derivative uses the deck's **same** WENO5 reconstruction and HLLC Riemann flux, including their stencil, coordinate transforms and configured smooth-branch weights. Form $G_n$ from the divergence of these owner-produced face fluxes and the matching linearised pressure metric and balanced vertical gravity terms. Use the common hydrostatic reference and preserve the balanced rest residual. Form $F_n$ as the full spatial operator minus $G_n$ at the same state, including the same face partition, so $F_n+G_n$ is the original spatial operator. Extra vertical correction after ARK would limit coupled order. [Deck WENO5/HLLC settings][jupiter-high] · [JW06 deck settings][deck] · [Reconstruction path][reconstruct-wrapper] · [Riemann flux path][riemann-wrapper] · [Reconstructed panel face exchange][high-face-exchange]

**Directional derivative choice.** Use centered directional finite differences (FD) in FP64 for r5: on the acoustic perturbation $v$, approximate the high-order flux derivative by $[\mathcal Q(\bar U+\epsilon v)-\mathcal Q(\bar U-\epsilon v)]/(2\epsilon)$ followed by the frozen projection and the same metric/source differentiation. Scale the direction with nondimensional state norms, choose $\epsilon$ on a verified linearity/roundoff plateau and check convergence as it changes. Use the same frozen reference and derivative policy for $G$ and stage-system products $v-a^I_{ii}\Delta t\,G'_n v$. Limit the algebraic error with a check of the actual stage residual. Track FD failures or nonsmooth branch crossings explicitly and retry when the stage fails accuracy or admissibility. Factor the common high-order flux into a register-free evaluator with scratch state, so probes do not book flux, floor hits or budget terms. FD reuses the existing WENO5/HLLC forward kernels and lets lane B assess the split before maintaining derivative kernels. Each centered action costs two flux evaluations and their halo/face-state work. Forward-mode AD could remove the step-size error and duplicate forward evaluations, but would require propagating tangents through the EOS, WENO weights, HLLC branches, metric transforms, halo/owner exchanges and custom CPU/CUDA kernels. It adds tangent storage, derivative arithmetic and branch/parity validation. The compact two-point operator is reserved for the §1 preconditioner. [Reconstruction wrapper and monitor][reconstruct-wrapper] · [Riemann wrapper and register][riemann-wrapper]

### Coupled stability and ARK stages

Sihe's coupled 1-D linear model uses no wind and no limiter. A compact implicit acoustic flux leaves a high-order residual in the explicit part. In this test, compact $G$ with ARK3 gives maximum amplification 1.000 at C = 1.4, 2 and 3, then 2.36 at C = 4 and 19 at C = 6. Its largest stable C is about 3.4. Compact $G$ with ARS(2,2,2) gives 1.17 at C = 2 and 5.8 at C = 4, with a largest stable C of about 1.85. Remove ARS(2,2,2) as a C = 4 cost comparator. With linearised high-order $G$, Sihe reports ARK3 maximum amplification of 1.000 through C = 6. These are reviewer-reported model values. Seam terms left outside $G$ add to the explicit remainder. Wind, limiting, seams and oblique propagation need separate tests. The 1-D result supports retaining the C = 4 target for qualification.

**Lane B coupled amplification gate.** At uniform rest, use the Fourier symbols of the implemented linearised WENO5/HLLC operator and the explicit remainder $F=L-G$ with the actual ARK3 tableaux. Evaluate the coupled amplification, for each acoustic eigenmode in the scalar case $R=1+(z_E(b^E)^T+z_I(b^I)^T)(I-z_E A^E-z_I A^I)^{-1}\mathbf1$, and take the maximum magnitude over $k\Delta x\in[0,\pi]$. Test a dense wavenumber grid with refinement around peaks and a C sweep through 4 including 1.4, 2, 3 and 4. Proposed acceptance is $\max\lvert R\rvert\le 1+10^{-6}$ throughout that interval in the reference calculation. Report through C = 6. As a negative control, substitute compact $G$ in the **split** while keeping the same full $L$ and confirm instability at C = 4. The production preconditioner stays out of the amplification operator. Run seam and oblique-mode tests after this gate. [ARK3 explicit tableau][ark-e] · [ARK3 implicit tableau][ark-i]

With ARK3's shared weights $b=b^E=b^I$ and shared abscissae $c=(0,2\gamma,0.6,1)$, $\gamma\simeq0.435867$, the order conditions reduce to $b^T\mathbf1=1$, $b^Tc=1/2$, $b^Tc^2=1/3$, and the two remaining coupled conditions $b^TA^Ec=b^TA^Ic=1/6$. There are three diagonal implicit stages. Evaluate time-dependent sources at their own stage time $t_n+c_i\Delta t$. The abscissae are non-monotone, so stage index does not order source times. [ARK3 explicit tableau][ark-e] · [ARK3 implicit tableau][ark-i]

**Relative residual and retries.** Form $Y_i=B_i+\Delta t\,a^I_{ii}G_n(Y_i)$ with $B_i$ from the earlier stages, and start from $B_i+a^I_{ii}\Delta t\,G_n(B_i)$ when admissible. On the normal path use one Newton correction. For $r_i=Y_i-B_i-a^I_{ii}\Delta t\,G_n(Y_i)$ use a relative test $\lVert r_i\rVert/(|a^I_{ii}|\Delta t\,\lVert G'_n\rVert\,\lVert Y_i\rVert)$ for diagonal stages, using consistent nondimensional row scales and a small denominator floor in quiescent cases. Sihe estimates $a^I_{ii}\Delta t\,\lVert G'_n\rVert\sim0.436\,C\approx1.7$ at C = 4 using the acoustic rate $c_s/\Delta x$. Measure the actual scale for the high-order operator. Start with a proposed $10^{-8}$ relative tolerance, tightened as needed in order tests so the stage defect stays below the temporal error. Check the actual residual after the correction. Allow a bounded additional solve, then reject and shorten the global step if needed. In proof runs report the fraction of attempted steps retried, by residual/solver and positivity cause, along with the extra Newton work.

**Per-stage positivity.** ARK3 has negative entries including $b_2\simeq-0.595$, $a^E_{42}\simeq-0.438$ and $a^I_{32}\simeq-0.094$. Before any stage EOS/flux evaluation and after the Newton update, require finite state, positive total and dry density, nonnegative species and EOS-admissible thermal energy. When this guard binds, reject the stage and retry the global step at a smaller timestep. For the final signed weighted update retain the separate combined-correction limiter based on an admissible conservative low-order update, with donor budgets across all outgoing faces and one shared limiter per face. Reject globally if that update cannot be made admissible. Expect third order where limiting is inactive. [ARK3 explicit tableau][ark-e] · [ARK3 implicit tableau][ark-i] · [VIC donor clamps][donor] · [Stage limiter][combine] · [Floors][floors]

| Pure acoustic model | Amplitude at $z=i2$ | Amplitude at $z=i4$ | Resolved modes at C = 4, amplitude / absolute phase error per step |
|---|---:|---:|---|
| Current `rk3s4` correction, θ = 0.55 | 0.336 | 0.671 | $k\Delta x=\pi/4$: 0.305 / 2.18 rad. $\pi/8$: 0.541 / 0.21 rad. |
| ARK3(2)4L[2]SA | 0.876 | 0.611 | $k\Delta x=\pi/4$: 0.757 / 0.45 rad. $\pi/8$: 0.936 / 0.06 rad. |

The pure acoustic table uses the centered one-direction symbol $z=iC\sin(k\Delta x)$ and Sihe's resolved-mode values. The modeled ARK3 phase lag at $z=i4$ is about 1.10 rad per step. This table concerns wave accuracy and is distinct from the coupled stability gate. Lane C applies the §4 acoustic cap alongside advective, source and output bounds. The pinned branch substitutes advective bounds for acoustic bounds in implicit directions. [Branch timestep][timestep] · [Global CFL and retry][global-dt]

## 3. Mass and energy

The present line solve moves dry gas and species in conservative pairs within each supported line. It updates the cell increment and then reconstructs register transfers by prefix sums. Energy is posted as a face row for lines without physical ends or line gravity, and as a cell amount otherwise. Current panel reconciliation precedes explicit divergence, which precedes VIC. Thus the closed-line mass identity is established in the implementation, while cubed-sphere mass and energy conservation need a shared update path. [Redistribution][donor] · [Face and cell posts][line-posts] · [Panel reconciliation][seam-order] · [Divergence][div-before] · [Correction][weight]

Assign one owner to every shared face, including intra-panel block faces. Send the signed, area-integrated flux after limiting. Use it for both adjacent cell updates and for the register. Lane A adds the intra-panel owner path. The Jacobian applies the same signed replacement in a register-free buffer, leaving budget posts to the physical flux update. For each conserved row, $V_i\Delta U_i=-\Delta t\sum_s\sum_{f\in i}\epsilon_{if}(b_s^E Q_{f,s}^E+b_s^I Q_{f,s}^I)$ plus named sources and boundary terms. Internal fluxes cancel algebraically even with an inexact Newton solve because the accepted increment comes from the weighted fluxes.

Use gas total energy (internal, including composition reference offsets, plus kinetic) with the same normal pressure work as the mass and momentum flux, and audit gas plus discrete gravitational potential energy. Horizontal transfers cancel in the corrected potential-energy budget when $V_k/V_j$ for levels $k,j$ along a column is column-independent (Sihe item 7). On the full, uncut Cartesian and gnomonic grids with common radial levels, cell volume separates into a horizontal factor and a level-dependent factor. The corrected discrete potential therefore gives a level the same mass weight across columns. [Cartesian product volumes][cart-volume] · [Gnomonic radial/solid-angle volumes][gnom-volume] · [Discrete corrected potential][pe]

For the accepted update, apply the radial face work and corrected potential-energy term in `hydro_forward.cpp:347–395` **once to the weighted sum of the stage x1 total mass fluxes**, rather than booking them independently per stage. Use $\sum_s(b_s^E F_{\rho,1,s}^{E}+b_s^I F_{\rho,1,s}^{I})$ with the accepted face fluxes for dry gas plus species, the same area/volume convention as the mass divergence, and the accepted $\Delta t$. This uses the linearity of the radial work in the mass flux and ties the energy budget to the mass transfer actually applied. Stage operators can use the consistent linearised gravity coupling for stability. [Energy storage][energy] · [Hydro energy offsets][offset-in] · [Offset restore][offset-out] · [Riemann pressure work][riemann-energy] · [Radial face work and corrected-PE term][radial-work]

**Sihe’s Q4 closure-test order.** Before any sphere run, pass a dry rest column, then a moist rest column with composition offsets, and then a JW06 column at C = 2 and 4 using those stage coefficients. Audit mass, gas plus corrected potential energy, and named boundary/source contributions. Require algebraic closure to floating-point roundoff on the closed tests and verify rest preservation and the weighted x1 work budget at both JW06 column timesteps.

## 4. Global proof plan

### Explicit control on each deck

Use `rk3s4` with horizontal explicit fluxes and x1-only VIC, scheme 9, after qualifying the vertical setup on each deck. Select the largest CFL shown stable with the grid, physics, precision and execution mode of the control. For Jupiter, apply the same sweep candidates, checkpoints and acceptance tests to captured and eager rk3s4, including any bracket refinements. Record the largest passing CFL for each mode and flag any difference. CFL 1.4 is the first production setting to test. Input CFL is a multiplier on the existing timestep bound. Report achieved acoustic C separately. [Scheme 9 and x1 default][vic-options] · [Branch timestep][timestep] · [CFL multiplier][global-dt]

**Proposed CFL sweep.** Compare one-simulated-day runs from the standard initialization and a developed-flow restart, including the JW06 day 8–9 window. Test CFL 1.4 and use each deck’s checked-in CFL as the initial lower-CFL anchor, with rk3s4 in both cases. If 1.4 passes, probe upward in steps of 0.1 until failure. If it fails, step downward in 0.1 increments until a stable result is bracketed. Refine to 0.05 and select the highest passing candidate. Require finite, admissible states without hydro redo or hard floor interventions in interior fluid cells, no growing grid-scale acoustic signal, and agreement with the lower-CFL evolution. Ghost-only modifications are outside the interior floor criterion. Use the day 8/9 field tolerances below for JW06 and a 1% volume-weighted relative RMS limit for pressure and density in the Jupiter sweep. Qualify the selected CFL over the full comparison interval and step down to the next passing candidate if it fails there. If the checked-in-CFL anchor fails, test lower candidates and diagnose the initialization, vertical setup or failure cause before using a lower-CFL comparator. If no tested anchor qualifies, leave that deck/mode’s gate pending and report the failure and clip counts. Report the selected CFL and failed brackets. The sweep intervals, increments and Jupiter field tolerances are untested proposals.

**Jupiter EOS-limiter clips.** Keep the deck’s EOS limiter enabled for both sweep modes. Lane C owns the device-side interior clip counter. Lane D reports it at every tested CFL, including 1.4 and rejected candidates, by mode and floor type. Disqualify a candidate CFL if the EOS limiter clips an interior fluid cell to a density, pressure or thermal-energy floor, even if the timestep is accepted by the driver. Record floor clips separately from ghost-only adjustments and species or conservative flux limiting. Those other interventions do not count as hard floor clips, and the sweep’s other rejection criteria still apply. The possibility that these hard clips already occur in production is an untested hypothesis. If no tested Jupiter CFL qualifies, leave the speed gate pending and report the floor statistics. [Jupiter EOS settings][jupiter-eos] · [Conserved floors][floors] · [Primitive floors][primitive-floors]

**Linfeng’s Q1 answer for JW06 correctness only.** JW06 is suitable from the CUDA side. The pinned tests contain FP64 six-versus-24-block bitwise comparisons and FP32 graph/eager comparisons. Run every JW06 correctness arm in the same mode, using eager for this plan. [JW06 device checks][jw06-device]

### Achieved C and implicit cap

For every accepted step, on both decks and in all arms, define $C_n=\Delta t_n\max_{f\in\mathcal H}[\max(c_{s,L}(U^n),c_{s,R}(U^n))/\Delta n_f]$. Here $U^n$ is the cell-centered accepted state at the start of the step and $c_s$ is the EOS adiabatic sound speed returned by `sound_speed` in the fluid rest frame. Use the larger sound speed from the two adjacent interior cells. Use $\Delta n_f=|\hat{\boldsymbol n}_f\cdot(\boldsymbol x_R-\boldsymbol x_L)|$, the physical separation of their Cartesian cell centers projected onto the shared unit face normal. Take the global maximum over all unique x2/x3 faces at every radial level, including same-panel MeshBlock faces and panel seams. Count each shared face once with its owner. Use the actual accepted $\Delta t_n$ after timestep limits, output clipping and retries. Report minimum, median and maximum achieved C and the fraction of steps where the cap binds. [EOS sound speed][sound-speed] · [Hydro timestep sound speed][sound-use]

Lane C computes the same start-state maximum before proposing a step. For implicit trials, cap the step at $C_{\rm target}$ divided by that maximum, with targets 2 and 4, alongside the existing non-acoustic bounds. Report achieved C when other bounds keep an arm below its target.

### JW06 correctness

Use the disturbed Jablonowski–Williamson case in `examples/jw06.yaml` and its analytic jet with a localized wind perturbation. The checked-in deck is a rotating, reflecting C48/L26 shell, with RK3 at CFL 0.5 and vertical implicit off. Use the qualified rk3s4 configuration above for all horizontal-explicit runs. Match grid, precision, physics and diagnostic sampling. The proposed run matrix is one nominal explicit member, one unperturbed dt-halved reference, a four-member perturbed-start explicit ensemble and implicit arms with C caps of 2 and 4. Plan a one-day pilot and 20 simulated days per main run as untested durations. [JW06 deck settings][deck] · [Analytic jet and perturbation][jet]

- **Explicit reference and ensemble.** From the same initial state, split each accepted nominal timestep into two equal rk3s4 steps, including steps clipped to output times. Check admissibility on the half-step schedule. Use the same schedule for the ensemble and shift only the localized wind perturbation center, east, west, north or south by a proposed 0.25° in longitude or latitude, one shift per member. This samples sensitivity to the initial wave disturbance with a fixed background flow. If the half-step schedule fails for a reference member, qualify a finer common schedule and document the change.
- **Deterministic check on days 8 and 9.** At both exact output times, compute volume-weighted latitude/radial profiles of zonal eastward $u$, $T$, and horizontal eddy kinetic energy $K_e=\tfrac12\overline{(u-\bar u)^2+(v-\bar v)^2}$ from physical east and north winds. For each profile, use the volume-weighted RMS difference from the unperturbed qualified reference on common bins. Start with the nominal dt/2 reference. Require RMS errors ≤ 1 m/s for $u$, ≤ 0.5 K for $T$, and ≤ the larger of $1\ \mathrm{m^2\,s^{-2}}$ and 10% of the reference $K_e$ RMS. These are untested acceptance tolerances. Require the nominal explicit control to meet the same thresholds. If it fails, compare the dt/2 and dt/4 references on both days. Use a proposed convergence criterion of at most one quarter of each day 8/9 tolerance, using the dt/4 profiles to set the thresholds. If the references agree to that criterion and the nominal control still fails against dt/4, disqualify that CFL for JW06 correctness and step down through the stable sweep candidates. Use the highest candidate that passes both stability and the day 8/9 check. After any CFL step-down, regenerate the dt/2 and dt/4 references from the newly qualified nominal schedule. Score both implicit arms against the new dt/4 reference, with the four-member ensemble on that same quarter-step schedule. If the reference pair fails the convergence criterion, refine the comparison and regenerate the ensemble on the qualified finer schedule before scoring. If no stable JW06 control passes the deterministic check, leave JW06 correctness unresolved.
- **Late-time ensemble check.** For each field, average the daily profiles over days 10–20 inclusive as a proposed late-time window. Use the same spatially weighted RMS difference from the unperturbed reference mean. Require the implicit distance to be at most 1.25 times the largest of the four explicit ensemble distances, with only roundoff allowance for a collapsed envelope. The factor 1.25 is an untested margin for the small ensemble. Publish the individual distances and field maps. Score the two C targets separately and require both checks for a correctness pass.

### Jupiter speed in lane D

Use the checked-in moist global deck `examples/jupiter_gcm.yaml`. It uses gnomonic-equiangle cubed-sphere geometry with one block per panel, 48×48 horizontal cells per panel and 100 radial cells. The deck specifies RK3 at CFL 0.45 with implicit scheme 9, no cycle limit (`nlim: -1`) and `tlim: 100.e5` s ($10^7$ s). Both timing pairs use rk3s4 controls with x1-only VIC, each at the largest stable CFL found by the common sweep. The production gate uses the captured control under Xi’s ruling at `1796604224.069399`. The C = 2 and C = 4 ARK arms use the same deck resolution, precision, physics and I/O settings. [examples/jupiter_gcm.yaml:55–76][jupiter-grid] · [examples/jupiter_gcm.yaml:103–119][jupiter-run]

Measure wall seconds per simulated day (86,400 s of model time) over identical intervals and hardware, with matched restarts, decomposition and output schedule. Use the same Jupiter deck, §4 CFL sweep, and §4 achieved-C diagnostic for the two pairs. The proposed plan uses three paired one-day windows from common early and developed-flow checkpoints, including active moist flow. Include solver work, communication, synchronization, rejected steps, retries and scheduled I/O in wall time. Report startup separately. Record the requested and actual execution modes, graph replays and any fallback, selected CFL, accepted timestep, achieved C, iterations, peak memory, limiter interventions and per-window timing. Break out the §1 cost terms by mode, including message and cut counts, packing, staging, orthogonalization, reduction, per-sweep kernel time and the slowest rank. Report stage guards, extra Newton corrections and retries per attempted step by cause. Choose the faster qualified implicit mode by measured wall seconds per simulated day on matched windows.

**Lane D results table.** Fill in every row with measured values. Achieved C is min/median/max for the control and implicit arms using the same definition above. The speed-up is the ratio of aggregate control wall seconds per simulated day to implicit wall seconds per simulated day over the same intervals.

| Pair | Implicit C cap | rk3s4 control and selected input CFL | Implicit execution mode used | Achieved C, control / implicit | Wall s/day, control / implicit | Net speed-up and role |
|---|---:|---|---|---|---|---|
| Production | 2 | Captured, largest stable CFL from the common sweep | Segmented capture if qualified and faster, otherwise eager. Record actual mode. | Pending / pending | Pending / pending | Pending, strict >2× gate |
| Production | 4 | Captured, largest stable CFL from the common sweep | Segmented capture if qualified and faster, otherwise eager. Record actual mode. | Pending / pending | Pending / pending | Pending, strict >2× gate |
| Eager diagnostic | 2 | Eager, largest stable CFL from the common sweep | Eager | Pending / pending | Pending / pending | Pending, algorithmic comparison |
| Eager diagnostic | 4 | Eager, largest stable CFL from the common sweep | Eager | Pending / pending | Pending / pending | Pending, algorithmic comparison |

A candidate clears the speed gate only when its production comparison shows **strictly greater than 2×**. It qualifies for the round when that C target also passes JW06 correctness. Confirm captured rk3s4 actually replays in the recorded production build/configuration. If that control is unavailable, the production result stays pending. The eager pair can still be reported.

**How to read the pairs.** If the captured-control comparison misses 2× and the eager pair clears it at comparable achieved timesteps, the working hypothesis is excess capture or host-cut overhead relative to the captured control. Use mode-specific profiles to test that hypothesis before attributing the gap to lane C. If segmented capture is already in use, profile its exposed host cuts. The eager pair already demonstrates the solver’s gain. If the modes select different stable CFLs or achieve different timesteps, report those differences and use wall time per accepted step and the §1 cost breakdown before attributing the gap.

**Illustrative timestep gains only.** If the captured control’s measured achieved C were 1.4, with comparable acoustic scales and binding implicit caps, the timestep-only gains at equal per-step cost would be 1.43× and 2.86× for C = 2 and 4. In that example the C = 4 arm could spend less than about 43% more per accepted step than the captured control and still clear 2×. Input CFL 1.4 is the controller setting. Achieved C comes from the face diagnostic above. Compute the actual comparison from accepted timestep ratios and mode-specific wall costs.

## Proposed lanes

Start after the design ruling, with Cheng’s stated priority for #406 review fixes (kickoff reply 1796602858.911679).

| Lane and deliverable PR | Acceptance tests | Dependencies and CUDA |
|---|---|---|
| **A. Geometry and shared faces.** PR for high-order stencil/face-state exchange, intra-panel owners on split panels and register-free owner replacement for $Jv$. | Face matching, signs/reversal, shared scalar amounts, unchanged budgets during $Jv$, and the delayed-receiver CUDA bitwise test against CPU. | First. Implement the new board ready/consumed handshake. Test local-stream and remote-rank high-order exchanges. |
| **B. Acoustic operator and solver.** PR for high-order WENO5/HLLC acoustic FD probes, immutable metrics and the separate compact linear preconditioner. | §2 coupled 1-D amplification gate through C = 4, report through 6, with compact $G$ as a negative control. Check FD step convergence, linearity, an assembled small-grid derivative, and oblique/seam modes. | Uses A. Cache two probe/halo/face-state buffers, split factor/solve, profile required exchanges, batching rendezvous, memory, sweeps and reductions. |
| **C. ARK, conservation and admissibility.** PR for the ARK stages, shared C cap/diagnostic, interior clip counter, weighted fluxes and device retry flags. | Stage source times and guards, temporal order, §3 ordered column budgets, scarce tracers, clip count vs. rejected CFL, cap across ranks, and rollback on forced Krylov exhaustion. | Uses A/B. Qualify captured rk3s4 independently. Add ARK3 segmented capture and graph/eager parity for the faster-mode Jupiter comparison. |
| **D. Global demonstration.** PR for the distributed JW06 driver, both deck controls and timing diagnostics. | Qualified CFL on each deck with interior clip counts at every tested CFL, JW06 correctness at C = 2/4, and one Jupiter timing table for both comparisons. | Uses A–C after column gates. Match GPU allocation and Jupiter workloads, use captured rk3s4 for the gate and record the faster qualified implicit mode. |

**Linfeng note 1 — batching rendezvous.** A launch spanning all process-local blocks needs one rendezvous per batched sweep. Charge the synchronization in eager and count a host cut if the worker rendezvous lies between graphs. Compare batching against block-local launches in the lane B kernel profile.

**Linfeng note 2 — Krylov abort.** Give ARK stage failure its own redo cause with residual, positivity and Krylov-exhaustion diagnostics. Keep it separate from the VIC solve bit. Reduce device flags through the existing global MAX and extend the restore-before-exit path to the new cause, including on retry-budget exhaustion. Agree on early exit before any rank skips a collective. Test a forced single-rank failure and verify all blocks restore and remove rejected budgets. [VIC device status][device-status] · [VIC failure report][failure-report] · [Redo reduction][redo-reduce] · [Retry and restore][redo-restore] · [Mesh rollback][mesh-rollback]

**Linfeng note 3 — proof layouts.** Of the two proof decks, only the JW06 2×2 split exercises intra-panel ownership and same-panel Schur interfaces. The checked-in Jupiter layout has one MeshBlock per panel, so its timing covers panel-edge ownership and the block-local preconditioner. [JW06 driver layout][driver] · [Jupiter layout][jupiter-grid]

**Linfeng note 4 — existing seam reconcile.** The ready/consumed handshake covers the new exchange. The potential write-after-read in the existing seam-reconcile path remains an untested hypothesis. Track a separate reproducer for that path and verify it before relying on back-to-back legacy reconciliation. [Existing seam board packing][owner-send] · [Existing board post/take][board] · [Existing unpack][owner-recv]

**Linfeng note 5 — captured rk3s4 qualification.** Require a bitwise graph-versus-eager test on the Jupiter GCM benchmark configuration and evidence of actual graph replays before accepting the captured control. Treat a capture/eager stability mismatch as a parity issue to diagnose before timing. The pinned executor accepts rk2/rk3, and its JW06 device test provides precedent for bitwise graph/eager parity. [Integrator allow-list][graph] · [JW06 device checks][jw06-device]

**Lane B device re-check.** Linfeng will re-check device cost and kernels for the change to high-order $G$, including two FD probes, reconstruction and face-state traffic, and the separately factored compact preconditioner.

**Lane C/D clip and timing notes.** Lane C counts actual hard floor modifications on active interior cells per attempt, by type, including attempts later rolled back. Exclude ghost-only, species-only and flux limiter events from this counter. Lane D reports the counts including at 1.4, records the faster qualified implicit mode, and diagnoses a possible capture gap from mode-specific timing and per-step work. Keep Xi’s captured-control >2× gate and the common table.

**Lane notes from Cheng’s review**

- **D, finding 4 — JW06 vertical control.** Scheme 9 stability on JW06 is unverified. Qualify x1-only scheme 9 before interpreting the CFL sweep or dt-halving comparison. The checked-in JW06 run uses scheme 0. If scheme 9 fails at low CFL, diagnose the vertical failure and qualify a matched vertical setup before resuming. [examples/jw06.yaml:22][deck]
- **D, finding 5 — JW06 driver.** The current driver selects one device and hard-codes three stages. Use rank-local device placement and enumerate the configured stage schedule for rk3s4 and ARK. Test acceptance, rollback, output times and rank/decomposition equivalence. [examples/jw06.py:73–121][driver] · [examples/jw06.py:144–175][driver-loop]
- **C, finding 6 — acoustic cap.** Implement the §4 face-based reduction and cap, which the pinned branch lacks. Verify identical spacing and EOS inputs in all arms, including at seams. Exercise cap-bound, advection-bound and output-clipped steps, including a global retry. [Branch timestep][timestep] · [Global CFL and retry][global-dt]
- **D, finding 7 — resources.** The r1 estimate of roughly 0.14–2.25 node-hours for three 20-day C48/L26 arms was optimistic. Budget separately for the added JW06 references, CFL sweeps and deeper L100 Jupiter deck. Keep the r1 JW06 starting-layout estimate of a 2×2 block split per panel on six GPUs with full radial columns. Pilot both decks, measure wall seconds per simulated day and peak memory, and extrapolate GPU-hours as the sum of GPU count × simulated days × wall seconds per simulated day ÷ 3,600. Include the sweeps, reference/restart preparation and repeats.

## Decisions and reasons

- Use a rigid, conforming cubed sphere with full radial columns and FP64 first. This isolates the seam and time-integration errors and gives a reference for later precision work. Start with dry global dynamics and use targeted moist transport tests to expose constituent budget failures.
- Use the projected, linearised high-order face flux for $G$ and the compact fixed line preconditioner inside GMRES. The line preconditioner reduces solve cost while the high-order split avoids the explicit acoustic remainder exposed by Sihe’s compact-$G$ test.
- Use lower-block-rank ownership and register-free replacement for the high-order derivative. Pack both probes by peer with the reconstruction halo and face states. A consumed event makes the lifetime of a reused board buffer explicit, including when a recipient falls behind.
- Cache immutable per-grid face and line geometry for concurrent directions. Start by batching all local lines because it increases the launched work while retaining the existing per-line algebra. Profile warp-per-line if the first design leaves low utilization.
- Use one-reduction CGS with a norm safeguard and a proposed restart length of 30. This limits collective latency and basis memory while allowing reorthogonalization. Use fixed-shape capture segments if qualified. Use the common eager mode for JW06 correctness. For Jupiter, Xi’s production gate uses captured rk3s4 and the best available implicit mode, with the eager pair reported to isolate the solver’s gain.
- Choose ARK3 at C = 4 and retain the present ADI as a Cartesian reference. Use centered FD for the projected high-order derivative to reuse the existing flux kernels and control differentiation error before taking on AD kernel and tangent-exchange maintenance.
- Use owner-produced integrated face fluxes and the existing discrete gravity energy budget. This gives a single balance for the integrator, limiter and diagnostics across both seam types.
- Use JW06 for reproducible eddy development and Jupiter for representative moist global timing, per Xi’s ruling. Qualify the best explicit CFL separately on each deck.
- Use paired shifts of the JW06 disturbance to sample late-time sensitivity with a small ensemble. Use day 8/9 errors in physical units and a dt-halved nominal run to check deterministic evolution before scoring late-time means.
- Require a JW06 nominal control to pass the day 8/9 test against a converged reference, stepping down the CFL if needed. A stable but inaccurate control cannot qualify the correctness comparison. Use the largest stability-qualified control on Jupiter’s independent timing sweep.
- Count hard interior Jupiter EOS floor clips as a failed CFL qualification. Retaining the deck’s limiter preserves the production configuration, while counting actual floor interventions keeps it from masking a CFL-dependent admissibility failure.
- Use the EOS acoustic speed and shared physical face-normal spacing for both the achieved-C diagnostic and the cap. This makes the timestep ratios comparable across integrators and panel bases.

## Questions for reviewers

- Are the proposed JW06 day 8/9 tolerances and perturbation magnitude suitable for the round, and which developed Jupiter checkpoints should qualify the CFL and timing windows?
- Does the projected high-order split pass the coupled amplification gate and preserve the chosen hydrostatic/reference state across seams with the measured FD error?
- Does the pilot show iteration-limited solves on a split-panel layout under the §1 budget, and does same-panel Schur recover enough time after its added exchanges?
- Confirm the corrected potential-energy and forcing budget to audit in the combined x1/horizontal path. Which moist EOS and depletion cases should qualify the first opt-in version?

## Pending reviews

- **Sihe:** re-check §2 and lane B. **Linfeng** and **Cheng’s agent:** delta-check the changed material only, including Linfeng’s lane B device re-check. Xi splits lanes after three approvals of r5.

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
[high-face-exchange]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L927-L966
[high-face-solve]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L1053-L1077
[reconstruct-wrapper]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/sweep.cpp#L228-L256
[riemann-wrapper]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/sweep.cpp#L356-L371
[jupiter-high]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/examples/jupiter_gcm.yaml#L87-L92
[cart-volume]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/coordinate.cpp#L575-L584
[gnom-volume]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/gnomonic_equiangle.cpp#L290-L300
[redo-restore]: https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/mesh/meshblock_redo.cpp#L50-L92
