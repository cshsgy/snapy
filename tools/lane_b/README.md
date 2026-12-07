# Lane B CPU prototype

The fork design base is `aa468d684b0a9b9d159b0815867037b2dec65dfb` and the native dependency is SNAPy at `e6325b3fb62bf1ae4a9b3c489e44de8d744ae581`. This prototype uses the one-block-per-panel Jupiter grid. The smoke run builds the action around a synthetic moist, stratified, windy state on the checked-in grid.

- `FrozenSphere` is the cache for one attempt. Build it from the starting primitives and reuse it for every action. Release the cache before constructing one for a retry. Inputs to the action are primitive pressure and horizontal velocity perturbations. The frozen isentropic projection sets the density direction to δp/c² and holds composition fixed. Output rows are conservative, including dry and species mass, momentum and energy. A stage driver needs to supply the EOS-consistent conversion of conserved directions, the full RHS and the vertical balance terms. The prototype includes the lateral metric and centrifugal terms of the horizontal action.
- The donor factors use the WENO5 candidates and nonlinear weights from the existing kernel. The Jupiter `shock: true` selection uses WENO5 for all rows. At zero WENO scaling, the acoustic tangent uses the smooth weights. The floor active sets zero the clipped donor derivatives. `freeze_fan` caches the fan decisions used to assemble the small face matrices. It uses the same HLLC contact and star-flux code as the primal. S* is differentiated inside the frozen contact tie. The moistened species and energy rows follow the same flux construction as the primal.
- The halo uses the cubed-sphere interpolating primitive exchange. The reconstructed face states use the non-interpolating cross-panel path, posting both dimensions before waiting. Flux responses use the shared owner-copy rotation on private tensors. The transport smoke check covers all panel orientations on six local blocks. Remote ranks and the CUDA exchange timings still need qualification.
- The analytic symbol gate assumes uniform rest. The full centered FD with scaled WENO at zero velocity is direction-dependent. The CPU test shows the non-additivity stays at two ε values. Consequently the (z=i4) check reports the frozen linear symbol alone. The separate windy, moist single-face test uses centered FD inside the frozen branch and checks the clamped density response.

## Reproduce CPU checks

From this checkout, set `PYTHON` to the existing CPU environment's Python and `FEATURE_BUILD` to the native feature-pin build. `BUILD` is a writable output directory. The build compiles the small harness and links the existing SNAPy library for Mesh, EOS, coordinates and exchange.

```sh
tools/lane_b/build_cpu.sh "$FEATURE_BUILD" "$BUILD"
LANE_B_LIBRARY="$BUILD/liblane_b.dylib" "$PYTHON" -m pytest -q -s tools/lane_b/test_gate.py
"$BUILD/lane_b_memory" 1
"$BUILD/lane_b_memory" 6
repo=$(pwd)
cd "$BUILD"
# Use the same data lookup as the existing C++ example if needed.
ln -s "$KINTERA_DATA/nasa9.dat" nasa9.dat
./lane_b_sphere "$repo/examples/jupiter_gcm.yaml" mesh
```

Use `liblane_b.so` on Linux. The memory executable physically writes the allocated donor and HLLC coefficients for one or six full-size blocks, and reads each cache while all blocks are live. The sphere executable reports the coefficient capacity including the per-cell acoustic projection, and the OS-reported process peak RSS separately. The full sphere run also allocates state, geometry and exchange scratch.

## Step 3 timing prototype

The owner names the machine and allocation before submission. The scripts print their commands by default and require an explicit execution flag and allocation details to start work inside an existing allocation. They never request an allocation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DNETCDF=ON -DBUILD_LANE_B=ON
cmake --build build --target lane_b_jupiter
python tools/lane_b/validate_cuda.py
python tools/lane_b/checkpoints.py
python tools/lane_b/step3.py --standard lane-b-checkpoints/standard --developed lane-b-checkpoints/developed
```

Use `--layout single-node` for six ranks and panels on six identical CUDA GPUs. On the eight-L40S node, expose the selected six in `CUDA_VISIBLE_DEVICES` before running step 0 and keep that mask for all subsequent commands. Each rank record and summary is labelled `screen-only` from the step 0 GPU inventory. The screen reports the speed projection without a deciding result. Prefer a qualifying one-node A100/H100-class run when available. Otherwise the six-node GH200 run supplies the deciding result.

For six GH200 nodes use `--layout six-node --hostfile "$HOSTFILE" --master-addr "$FIRST_HOST"` consistently for all three scripts. Use an Open MPI hostfile with six distinct reachable hostnames in rank order and one hostname per line. The first host must accept the native TCP rendezvous on the chosen `--port`. Expose one GPU per node. Use the same shared working directory, software and data paths across nodes and an Open MPI launcher that can start ranks inside the approved allocation. Open MPI places one rank per node. SNAPy uses the CUDA-aware UCX build of commux for halo and seam traffic in both layouts.

The single-node timing reservation estimate is 2–4 wall hours (2–4 node-hours). Use that as a planning window for the six-node pilot (12–24 node-hours at the same duration), with the actual duration still to be measured. Allow 10–20 minutes within the window for device validation and the separate column probe as a planning estimate. Budget build and checkpoint spinup separately. Nsight Systems must be available on every participating node. The owner supplies the machine, allocation, host mapping, GPU visibility, and any site-specific network settings after review.

Job step 0 is `validate_cuda.py --execute` inside the approved allocation, before checkpoint generation or timing. On an 8×6×6 Jupiter grid per panel it compares both the FP64 horizontal action with halo and seam exchanges and the separate radial action with their CPU references on all six ranks. Each conservative row uses the max absolute difference over interior cells divided by a reference scale. The three momentum rows of the horizontal action share one scale, the max absolute CPU reference over those rows, because the radial row of the horizontal operator carries only the lateral metric term and is about 1e-6 of its horizontal momentum rows; measured against its own maximum, round-off at the momentum scale reads 1e-11 there. Every other row, and every row of the radial action, uses its own max absolute CPU reference. A zero reference row must agree exactly. Each rank report and its JSON list every row's absolute error and own-scale relative error next to the gate value. A rank error above 1e-13 in either action stops the run. It also checks radial additivity at 5e-10 and zero net column wall mass at 1e-13. The receipt pins the executable and full deck hashes, machine and allocation, selected layout and ordered hosts, and each rank's placement and GPU inventory. Each action report must match `cuda:local_rank`, which is `cuda:0` on every one-GPU node. The driver checks the receipt before launching later work and rejects missing or failing parity for either action. Each rank rechecks its host, local rank and CUDA visibility before running.

For each layout, use a distinct job output directory or run from a separate shared run directory with the driver, deck and data visible. In order, the commands to prepare are:

```bash
layout_args=(--layout single-node)
# For six nodes, use the following instead.
# layout_args=(--layout six-node --hostfile "$HOSTFILE" --master-addr "$FIRST_HOST")
common_args=("${layout_args[@]}" --machine "$MACHINE" --allocation "$ALLOCATION")
python tools/lane_b/validate_cuda.py "${common_args[@]}"
python tools/lane_b/checkpoints.py "${common_args[@]}"
python tools/lane_b/step3.py "${common_args[@]}" \
    --standard lane-b-checkpoints/standard --developed lane-b-checkpoints/developed
```

These commands print the launch plan. The owner adds `--execute` to each in order inside the reviewed allocation and waits for each prior step to pass.

The checkpoint procedure constructs the moist column from the deck using the same adiabatic/isothermal method as the native example with reproducible panel perturbations. It saves one standard checkpoint, then integrates the eager rk3s4 control at the 0.45 anchor to make a developed checkpoint. The proposed spinup is one simulated day. Each snapshot is six conserved panel files plus the same physical time and cycle. An SHA-256 manifest records every panel and the input deck. Both arms reload the same verified developed bytes. Both candidate CFL states use the same standard and developed snapshots. Timings disable actual outputs and retain the same virtual output-time clipping.

The eager implicit runner evaluates stage one directly and solves one linear right-preconditioned system at each remaining ARK stage. GMRES restarts at 30 and reuses the common block-local upwind characteristic line factors across all stages. The basis and residual use row-scaled conservative vectors. The code estimates the frozen action rate from a deterministic norm probe and tests the true residual. The local line approximation uses homogeneous incoming characteristic perturbations, with each line sweep applied independently of halo and register updates.

The frozen operator includes the native gnomonic halo and the non-interpolating seam face-state exchange, the CUDA WENO donor and HLLC fan actions, and native owner replacement. The current implementation builds the same FP64 coefficient factors on the host and uploads them once per attempt. Its timing charges those copies and the assembly to setup. The horizontal action includes the lateral metric and centrifugal terms. The Jupiter prototype evaluates the native vertical VIC at a common positive γΔt for the ARK RHS, keeps the native explicit control's VIC stage fractions, and applies the independent saturation and chemistry operators at the end of an accepted step. This is a timing prototype. The vertical split, positivity, and gravity/energy closure still need validation at production cadence. A large step that repeatedly fails the true-residual or admissibility checks is retried at half its proposed timestep and is identified in the results.

The controller brackets the largest passing native eager rk3s4 CFL from 1.4, with a 0.45 lower anchor, both checkpoint states, and 0.05 refinement. It prints exact launcher commands and saves each rank's JSON. It records the slowest rank, GPU model, accepted duration and Courant numbers, floor-marked attempts and retries, per-stage and per-step Krylov counts and true residuals. The implicit timestep uses the requested acoustic C divided by the maximum horizontal acoustic rate and the r7 1.86 limit divided by the maximum face-normal horizontal wind rate. It also honors native x1 advection, configured shear and native source bounds, horizon and output alignment, and retry halvings. The native horizontal advection CFL of 1.0 is replaced by the ARK limit only in the implicit arm. The native control uses its usual limit. The report counts the binding cap before retries among accepted timed steps and excludes warmup. The speed calculation uses accepted simulated seconds.

The screen saves C=4 timed retry counts, fraction of step proposals that retried, and causes before running the profiles. Use a matched comparison to identify any increase at the 1.86 cap.

Timed steps begin with a device synchronization outside the stopwatch. Initial mesh, checkpoint and geometry setup precede it. The control evaluates its achieved-C diagnostic before that boundary and skips it in the kernel trace, while ARK must pay for its rates because they set its timestep. Each native control stage and each ARK RHS has the same device synchronization boundaries. Control stage time includes the native update and ghost work. ARK RHS and action timers include their exchanges, including those of the frozen Jv norm probe. The per-attempt cache build is tracked separately from these phases and remains part of total step cost. Profile runs warm up for three steps by default before the timed 20-step window and CUDA profiler range. Each rank writes its own Nsight trace in both layouts, and the controller exports the per-kernel CSV from the slowest rank. The same slowest profile rank and window supply all three reported shares using halo, face-state and owner handoff, action and RHS times. Unprofiled step and action times drive the vertical-inclusive budget.

### Separate vertical timing

R7 requires the combined frozen acoustic and balanced-gravity action. Extending the stage operator and its preconditioner is a separate numerical change. The pinned Jupiter radial path rebuilds a hydrostatic reference, reconstructs the perturbation, restores the reference with positivity fallbacks, and couples the radial pressure stress to the face form of gravity work and corrected potential energy. The current horizontal action supplies neither that radial flux nor its pressure response. [r7 §2](https://github.com/JiachenLiu-Atmos/snapy/blob/aa468d684b0a9b9d159b0815867037b2dec65dfb/docs/horizontal-implicit-design-draft-r7.md#L205) · [Native radial reconstruction](https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L675-L746) · [Radial metric pressure force](https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/coord/gnomonic_equiangle.cpp#L554-L572) · [Gravity work](https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/hydro/hydro_forward.cpp#L347-L409)

Time a separate frozen column on the same six rank/device assignments and from the same developed checkpoint as both implicit targets. The probe uses the native well-balanced reference at setup, then a signed reference-pressure scan with a differentiated top anchor, five-point frozen reconstruction with reflecting ghosts, branch-frozen HLLC including contact-pressure response, radial metric/pressure force, the density gravity source, and native face and corrected-PE work. It is limited to Jupiter's uniform, unsplit, reflecting x1 columns. It uses the mean of the two perturbed reference face pressures for the perturbed cell pressure and freezes the reference density/pressure ratios. Those choices approximate the tangent of the native guarded reconstruction and ratio smoothing. The projection therefore estimates time for this separate column action. A production combined operator still needs a verified full radial tangent and joint iteration measurements. [Native reference density guard](https://github.com/JiachenLiu-Atmos/snapy/blob/e6325b3fb62bf1ae4a9b3c489e44de8d744ae581/src/recon/x1_reference.cpp#L198-L232) · [Existing horizontal solve and RHS VIC](https://github.com/JiachenLiu-Atmos/snapy/blob/a6b07af35ebe911d7e0b67fd6746e0e1d1f1bd18/tools/lane_b/mesh_ark.cpp#L307-L365)

Warm three actions and record 30 synchronized operator calls and three timed cache builds by default. Charge the vertical accumulation write. The horizontal timing already includes the shared conserved-to-primitive projection and vector packing. No x1 halo or seam exchange is needed with a full column on each block.

For each target define `N_A` as the measured horizontal action count per accepted step, including all timed retries, and `N_T` as timed attempts per accepted step. The vertical-inclusive projected candidate cost is the measured horizontal candidate step cost plus `N_A T_v + N_T S_v`. Use the maximum rank mean for the vertical action `T_v` and setup `S_v` and report their ranks. Compare this cost with the slowest-rank eager rk3s4 step at the measured stable CFL, using the ratio of accepted timesteps. Recompute `k*` with `T_h + T_v` as the action cost and the extra setup charged. The >2× comparison uses this vertical-inclusive projection. Horizontal-only speed is an upper bound in this budget. GMRES k at C=2 and C=4 is provisional because it comes from horizontal solves.

The eager control's native weighted VIC and the candidate's common γΔt VIC are already inside the respective RHS times. Keep those charges once and add only the separate frozen column action and setup. The horizontal action time already includes its halo, face-state and owner exchanges. Report the exchange share separately and count those costs once. JW06 must use the VIC treatment that was timed, with the native control weights and the same candidate VIC treatment. Lane C does not inherit γΔt VIC from this timing prototype.

The output records per-GPU allocated and reserved CUDA allocator peaks, setup high-water, initial mesh allocation, coefficient bytes and reserved basis capacity. `cudaMemGetInfo` adds device-wide free bytes after mesh setup and at the end, and total capacity. These readings are samples alongside the allocator peaks. Compare the results to the planning inputs of roughly 1.96 GiB mesh, 1.21 GiB assembly residual, 0.668 GiB cached coefficients and 0.75–1.0 GiB GMRES workspace per GPU. The mesh and assembly figures derive from CPU RSS. The workspace range is a planning estimate, and restart 30 reserves capacity for 31 basis vectors. GPU accounting needs the actual CUDA pilot.

The direct dense CPU test uses `lane_b_ark_test` and an independent two-block dense solve to validate all stage states, output, source times and iteration counts. CPU build instructions above also produce `lane_b_jupiter`. Run it on a small cubed sphere using `--device cpu --blocks-per-process 6` and an explicit short duration. Use `--warmup-steps 0` to retain rows from a one-step run.
