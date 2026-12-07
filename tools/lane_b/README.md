# Lane B CPU prototype

The fork design base is `aa468d684b0a9b9d159b0815867037b2dec65dfb` and the native dependency is SNAPy at `e6325b3fb62bf1ae4a9b3c489e44de8d744ae581`. This is a CPU prototype on the one-block-per-panel Jupiter grid. The smoke run builds the action around a synthetic moist, stratified, windy state on the checked-in grid.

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

## Step 3 timing plan

`python tools/lane_b/step3.py` prints the launch plan. The machine, allocation, CUDA driver and both standard/developed checkpoints are owner-fill values. The job requests one node with six matching FP64-capable GPUs and CUDA-aware UCX. Use six ranks and one panel per GPU. The initial reservation estimate is 2–4 node-hours, pending hardware and a pilot. The owner confirms submission and posts the machine and allocation to the thread first.

The controller targets the CUDA measurement driver still to be connected to the device action and the fixed compact line preconditioner. Keep both arms eager and use the checked-in Jupiter physics and limiter. Begin at input CFL 1.4 and use the 0.45 checked-in anchor. Screen each CFL on both checkpoints for finite and admissible interior states, no redo or hard floor clips, bounded grid-scale pressure perturbations, and volume-weighted relative RMS pressure/density within 1% of the anchor. Keep identical virtual I/O cadence. Report the input CFL separately from achieved (C) as defined in r7. Run the implicit arm at (C=2,4), with one right-preconditioned GMRES solve per diagonal stage and the fixed factors and (10^{-8}) true-relative residual criterion.

The runner receives the flags printed by the plan and writes `summary.json` inside each case's output directory from rank zero. Mandatory keys include `execution`, `rank_count`, `stable`, `redo` and `interior_floor_clips`. Timing cases also return `accepted_steps`, `simulated_seconds` and `step_seconds` (slowest rank). The implicit arm returns `rhs_seconds`, `action_seconds`, `exchange_seconds`, `other_seconds_per_step`, `actions_per_step` and `k_per_stage`. Record GPU model, mode, achieved-C distribution, retries, peak device memory and all rank and stage times in the raw output. Time an uninstrumented steady window separately from short CUDA-event/Nsight profiles. Identify the slowest rank and split the action into local reconstruction and flux, halo of v, face-state exchange, owner-copy replacement, packing and exposed waits. Count overlapping intervals once. Report exposed exchange as a share of the action and of one RHS.

The controller computes measured timestep ratios, the break-even k beside per-stage k, and the projected and observed speed-ups against the fastest qualified eager control. No CUDA or allocation was opened during CPU qualification.
