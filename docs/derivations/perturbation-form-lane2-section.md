# Lane 2: FP32 end to end and the Straka speed gate

Section draft for `docs/derivations/perturbation-form.md` (author: Sihe; reviewers Zoey (CUDA), Linfeng, Tianhao (independent timing on dungeon3)). Source read at snapy `2a731e3f`, pyharp `fb4376e0` (installed 2.8.2), kintera `e34f5753`. One measurement was run: the FP64 denominator of gate 3 on the L40S (§2.7). Budget: 300 net source lines, stacked on lane 1.

## 2.1 What the current policy does and what the mode changes

`PrecisionPolicy` (src/mesh/precision_policy.hpp) keeps one dtype row per quantity. Under `dynamics.precision: float32` only `kFlux` is narrow (storage and compute) and `kReference`/`kImplicit` compute narrow; `kHydroState`, `kBackup`, `kScalarState`, `kPrimitive` stay wide (FP64). Every stage therefore casts the FP64 state down for reconstruction and the face solve and casts the flux divergence back up for the RK combine (`PrecisionPolicy::cast/store` call sites: meshblock.cpp ×3, meshblock_restart.cpp ×3, scalar.cpp ×1), which is where docs/notes/fp32-straka-speed-plan.md found FP32 4.15 % slower than FP64 on captured GPU time.

With `dynamics.perturbation: true` and `precision: float32` the mode sets every row to `{float32, float32}` except `kReference` (storage FP64, compute FP32 via a cache filled once) and `kImplicit` (out of scope in round 1; refused with the mode, see 2.4). The stored state is the perturbation (lane 1's rows) in FP32; u0/s0 backups FP32; primitives FP32; the flux register FP32. There is no `.to(dtype)` inside a stage. With the key off the table is built exactly as today (bitwise).

Reference statics (ρ_h, p_h, Θ_h, G_h, C_h, h_h at cells and faces, and the kintera reference rows) are built by lane 1's reference builder in FP64 (an `Fp64Store`, as `hydro.ref` today) and cast once into FP32 buffers registered next to them at `reset()`/first use; a reference change (restart, `set_reference`) invalidates the cache. Inside a stage the FP32 copies are read; nothing is converted.

## 2.2 RK through pyharp's integrator

`harp::IntegratorImpl::forward(s, u0, u1, u2, out)` computes `w0 u0 + w1 u1 + w2 u2`; the `out` path (`at::add_out` + `add_`) requires u0, u1, u2 and out to share dtype and device (integrator.cpp:68–78). For every scheme in the table w0 + w1 = 1 (Shu–Osher form), so the reference cancels exactly in the combination: w0 (ρ_h + ρ'_0) + w1 (ρ_h + ρ'_1) + w2 dt R = ρ_h + (w0 ρ'_0 + w1 ρ'_1 + w2 dt R). The integrator combines the stored perturbations as they are; its output buffer is the FP32 state itself (snapy passes `state` as `out`, meshblock_advance.cpp:375), so no FP64 appears.

One thing to change on the snapy side: `stage_combine` routes to the fused CUDA `call_rk_stage` kernel only when `state.scalar_type() == torch::kFloat64` (meshblock_advance.cpp:360). An FP32 state falls back to the three-op `Integrator::forward` path (three launches, two temporaries). Lane 2 instantiates the fused kernel for float (dtype-templated, ~15 lines) so the FP32 arm is not handicapped on the very kernel the gate measures. Key off: FP64 still takes the fused kernel, bitwise.

## 2.3 Graph capture

`StageExecutor::config_reasons` (stage_executor.cpp:652–736) admits ideal-gas/ideal-moist, lmars/hllc, rk2/rk3/rk3s4, Cartesian or cubed sphere, no x1 split, no EB, the dry limiter or ideal-moist species rows. The mode adds one allow and one refusal: `dynamics.perturbation` is admitted on that same list (no new host step: the reference statics are device buffers read by address, so the graph key gains no field — `GraphKey` carries device, state names/layout, store and config generations, dt, implicit options and the thermo epoch, and none of them changes between steps in this mode), and `perturbation` with the vertical implicit correction, EB, conversion order 4 or `moist-mixture` is refused by name (round-1 scope). Capture and replay counters must read captures == graphs per (block, stage, segment), replays == graphs × steps, eager 0, re-captures 0, as the rk3s4 strict test asserts today (test_graph_rk3s4_strict.py).

## 2.4 "No casts inside a stage": how it is checked

Two checks, one in the suite and one in the PR body:
* Suite (one test, promise: an FP32 perturbation step performs no dtype conversion): `tests/test_perturbation_no_cast.py` runs one step of the Straka deck under a `TorchDispatchMode` probe (not the profiler: the mode sees every aten op the C++ step dispatches, with the real tensors, so dtypes are read directly rather than parsed from a trace) and asserts that no op mixes floating dtypes among its tensor inputs and outputs with more than one element (the host dt scalar is the one allowed single-element exception), that `hydro_u`, `hydro_w`, `scalar_s`, `scalar_r` are FP32 after the step, and that three cuda-graph strict steps replay bitwise against the eager block (captures = stages, eager 0). Key off (`--key-off`): the state stays FP64 and the probe is not a promise; the test only checks the dtype. RED today: the deck with `dynamics.perturbation` cannot be built and the test exits 1 saying so.
* Body: the kernel-count and dtype table of one stage from the profiler (launches, FP64 kernels = 0 on the FP32 arm).

## 2.5 pyharp radiation (audit only)

Radiation takes totals (T, p, composition) and returns a heating increment. In the mode the totals are formed once per radiation call outside the hydro stage (reference + perturbation, in FP64 or FP32 as the radiation module requests) and the heating comes back as an FP32 increment on E'. Round 1 audits the call sites (`pyharp` ↔ snapy `forcing` hooks) and records which dtype each one wants; no code change unless a stage-internal call is found.

## 2.6 FP32 error budget on Straka, and how the energy flux is formed (Cheng's point (b))

Cheng's estimate: the background enthalpy flux (E_h + p_h) u is large and its divergence nearly cancels; FP32 rounding per stage ≈ ε₃₂ · M · γ p_h/(γ−1). Check: γ p_h/(γ−1) = 3.5e5 Pa, Straka's cold-bubble front reaches u ≈ 30–35 m s⁻¹ (M ≈ 0.09–0.1), ε₃₂ = 1.19e-7 → 3.8e-3 Pa per stage, the same order as the 2e-3 Pa quoted. That figure is per stage; over 9000 steps × 3 stages a random walk gives ≈ 0.6 Pa, a systematic drift up to 100 Pa, against p' of a few hundred Pa. So the naive face flux (E_h + p_h)_f u_f is not acceptable in FP32, and the fix is in how the flux is formed, not in the storage. Write the total specific enthalpy as the reference plus a departure, h = (E + p)/ρ = h_h + h', with

    h_h = (E_h + p_h)/ρ_h (static, per face, cast once),      h' = (E' + p' − h_h ρ')/ρ,

so that (E + p) u = F_ρ (h_h + h') exactly, with F_ρ = ρ u the mass flux (Xinyue's check on the lane-1 prototype, 1796748422: this split matches the correct flux to 1e-12 Pa in FP64; the earlier draft of this section had F_E = (E' + p')_f u_f + h_h,f F_ρ, which drops the term h_h ρ' u and is off by up to 50 Pa per stage; corrected here). The face flux is then

    F_E = h_h,f F_ρ + h'_f F_ρ,

h'_f reconstructed like the other perturbation quantities (every term of h' is O(perturbation)), and the divergence of the first term is booked like the face-mass gravity work (gravity_work_from_face_mass, src/hydro/gravity_work.hpp): per cell, Σ_faces h_h,f F_ρ = h_h,c · div F_ρ + Σ_faces (h_h,f − h_h,c) F_ρ. The first part is the cell's own mass tendency (already an FP32 perturbation quantity, the ρ' update) scaled by a static; the second is a sum of small differences (h_h,f − h_h,c ≈ c_p (dT_h/dz) Δz/2 ≈ 10 J kg⁻¹ for Straka's 100 m cells) times the mass flux. Both are O(perturbation): the per-stage rounding becomes ε₃₂ · max(h_h |div F_ρ| dt, |Δh_h F_ρ| dt, |h'_f F_ρ| dt) ≈ ε₃₂ · 3.5e5 · |Δρ'| ≈ 4e-5 Pa for |Δρ'| ≈ 1e-3 kg m⁻³ per stage, two orders below the naive form and well below the p' scale over the whole run (≈ 0.2 Pa systematic worst case). At rest F_ρ = 0 and both parts vanish exactly (all forms are exactly zero at rest in FP32 and FP64 in the prototype, as Xinyue measured). This is the discrete counterpart of lane 1's point (a) (E' stored, the potential energy through the face-mass work); the enthalpy transport of the reference is the same kind of telescoping term, and the two can share the face-mass bookkeeping. Ownership: lane 1 forms the flux; lane 2 measures the budget on Straka and asserts it in the gate (below). Open (Xinyue): whether the FP32 gain of the split shows up in θ' rather than p'.

Measured per-stage FP32 round-off on the lane-1 torch prototype (Xinyue, 1796748820; a 100 m bubble state at 300 s on 64×256, against FP64): p' 1.82e-3 Pa (LMARS, stock energy rows) and 1.31e-3 Pa (split); HLLC 1.05e-3 / 1.07e-3 Pa; θ' 2.11e-6 K stock and 1.14e-6 K split (the split's gain, 1.6–1.9× across both solvers); every form exactly 0 at rest; over a 300 s FP32 LMARS run (4200 steps) both forms end within 0.30 Pa in p' and 1.9e-2 K in θ of FP64, with no large drift. So the per-stage p' figure is ≈ 1e-3 Pa in either form, not the 4e-5 Pa this section first estimated for the enthalpy term alone: the likely floor (Xinyue's hypothesis, 1796749175, not yet isolated by a measurement: it goes in the note as an explanation, and gate 2 in snapy is where it gets confirmed together with the drift beyond 300 s) is the mass flux F_ρ = (ρ_h,f + ρ'_f) u_f and the momentum flux, formed at total scale in FP32 (ε₃₂ ρ_h |u| dt/Δx per stage in ρ', times c² in p' ≈ 4e-4–1e-3 Pa), which a flux-form perturbation method carries in any case; the enthalpy split removes the energy row's share and shows up in θ'. Consequence for the lanes: lane 1 keeps the stock energy rows at zero extra lines, with the h' split as the fallback (+40 lines LMARS, +75 HLLC, sharing the face weight with the gravity work) if the Straka accuracy gate shows an energy-flux error; lane 2's budget line for the note is p' ≈ 1e-3 Pa per stage in FP32 (both forms), θ' ≈ 1–2e-6 K per stage, 0.3 Pa / 2e-2 K after 300 s on the prototype, to be confirmed in snapy by gate 2 (θ' fields, front position, min θ', mass and energy drift at 300/600/900 s against the stock FP64 deck).

## 2.7 Gate 3 as ruled (restated verbatim) and the measurement details

Gate 3 (Cheng, 2/2 reply): *Speed: the stock Straka physics (ideal-gas, LMARS, WENO5, RK3, the tracer on), both sides under cuda-graph on the same GPU, three alternating pairs, median cell updates per second. Sweep from 64×256 up; the gate is 1.5x at 1024×4096 or larger. Report the small grids too. Tianhao repeats the timing on dungeon3.*

Measurement details (not new thresholds):
* Deck: examples/straka.yaml with `cells` scaled, `nb2: 1` (one block per process), no outputs, `ncycle_out: 0`, `execution: cuda-graph`, `execution-strict: true`; the FP64 arm is the stock deck; the FP32 arm adds `dynamics.perturbation: true, precision: float32`. Initial condition from straka.cpp's formula (the cold bubble, tracer = z/6400 clipped) as tests/run_fp32_straka.py builds it.
* Time step: dt = 0.1 s × 64/nx1 (the stock 0.1 s at 64×256 scaled with the cell size; `max_time_step` is asserted ≥ dt at every grid).
* Window: 20 warm-up steps (captures and the first replays), then 100 timed steps bracketed by `torch.cuda.Event` records with a `synchronize` at the end; wall time recorded alongside. cell updates/s = nx1 · nx2 · 100 / elapsed. `execution_report()` deltas over the window must show replays = 100 × stages × blocks and eager = 0, else the run is void.
* Pairs: three alternating pairs per grid (FP64, FP32, FP32, FP64, FP64, FP32), same process order on the same GPU with nothing else running; the median per arm; the ratio of medians is the gate number at 1024×4096 and reported at every grid. `check_redo` = 0 and finite state asserted after each window.
* GPU: NVIDIA L40S (hft-dev-east, CUDA 12.8, torch 2.10.0+cu128); Tianhao's repeat on dungeon3 with the same script and SHAs.
* Script: the bench is a measurement of gate 3, not a promise the code makes, so it stays out of `tests/` (Xi, 1796748130). `straka_bench.py` lives with the gate record outside the repo (the same script goes to Tianhao for the dungeon3 repeat so both machines use one window); if it ever ships, it goes under the existing benchmark/tools location. The PR body carries the gate-3 record: both arms' timing table at every grid, the exact command line, the candidate and baseline full SHAs, the package note, GPU/driver/torch versions and the capture evidence (replays asserted, eager 0).

FP64 denominator measured today (pkg at main `2a731e3f` + #410's EB-only changes, L40S, 20 + 100 steps, three repeats, cuda-graph strict, eager 0, replays 300 per window):

| grid | ms/step (median) | cell updates/s | peak alloc |
|---|---:|---:|---:|
| 64×256 | 2.677 | 6.12e6 | 18 MiB |
| 128×512 | 3.559 | 1.84e7 | 70 MiB |
| 256×1024 | 7.889 | 3.32e7 | 268 MiB |
| 512×2048 | 28.36 | 3.70e7 | 1057 MiB |
| 1024×4096 | 146.37 | 2.87e7 | 4207 MiB |

The denominator the gate uses is the 1024×4096 row: ≈ 146 ms per RK3 step, so 1.5× means ≤ 97.6 ms per step for the FP32 perturbation arm on this GPU. The throughput peaks at 512×2048 and drops at 1024×4096 (4.2 GiB resident; the L40S's 48 GB holds it, so this is bandwidth, not paging), which the FP32 arm should help most: half the bytes per cell.

## 2.8 Key off and the fp32 ctest labels

With `dynamics.perturbation` absent the policy table, the combine path and `config_reasons` are unchanged, so main's results stay bitwise on CPU (gate 7). The existing `fp32-foundations`, `fp32-compute`, `fp32-dynamics`, `fp32-pressure-scan` labels keep passing: the mode does not touch `precision: float32` on the anomaly path.

## 2.9 Line budget (net source lines, ≤ 300)

| item | lines |
|---|---|
| PrecisionPolicy: the perturbation+float32 row table, cache-once reference rows | 25 |
| StageExecutor::config_reasons: admit the mode, refuse the out-of-scope combinations by name | 15 |
| fused `call_rk_stage` for float (template instantiation + dispatch) | 15 |
| reference FP32 cache next to `Fp64Store` (fill once, invalidate on set) | 35 |
| flux register / primitive / backup storage dtype from the policy (replace the hard-coded wide dtype at the ~7 cast sites) | 40 |
| restart: write/read the FP32 perturbation state with the #367 anomaly metadata plus a dtype field | 30 |
| stage dtype assertions (debug) | 15 |
| total | ≈ 175 |

Tests (not counted): exactly two, one per caller-facing promise — the no-cast probe (2.4) and `tests/test_rk_stage_dtypes.cpp` (the fused CUDA stage combine is pyharp's `Integrator::forward` bitwise in FP64 and in FP32, the one kernel this lane adds a dtype to). Key-off bitwise parity against today's path is not a single-build test: it is measured across two builds (the main package and the branch package, hash of the state after N steps of the stock FP64 deck and the anomaly `precision: float32` deck, CPU and CUDA) and recorded in the PR body, with the existing capture and fp32-labelled ctests (test_stage_executor_capture, test_graph_rk3s4_strict, fp32-foundations/compute/dynamics/pressure-scan) staying green as the suite's side of it. The paired benchmark (2.7) and the Straka accuracy runner (gate 2: θ' fields, front position, min θ', mass/energy drift at 300/600/900 s against the stock FP64 deck) are measurements: scripts outside the suite, numbers in the PR body.

## 2.10 Dependencies and order

* Lane 1: the perturbation rows, the reference builder with face values and h_h, and the energy-flux form of 2.6 (lane 1 forms it; lane 2 measures). Lane 2 stacks on `perturbation-core`.
* Lane 3 kintera: not needed for the dry Straka gate; needed before the FP32 moist run (Bryan) — the FP32 storage of species rows passes through `forward_increments` unchanged.
* Lane 2's own ETA: code after lane 1's state rows land on a pushed head; the benchmark harness and the FP64 denominator are ready now. Two lane-1 details the gate deck depends on (Xinyue 1796751887): the builder's placeholder refusal of any EOS but ideal-moist is lifted in the same commit series as the perturbation stage path, so the stock ideal-gas Straka deck of gate 3 is admitted on the head lane 1 pushes for its PR (lane 2 stacks on that head, not on the local builder commit a4174b34); and the deck keys are lane 1's `reference-column` block (bottom pressure, T or θ against height, species by name), which the probe test and the paired bench adopt verbatim from lane 1's Straka column once it is pushed, so both lanes build the column from the same bits.
