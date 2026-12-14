# CANOE-138 item 4: reproducing the fix-only table at the lane-2 head

The scripts in this directory are the ones that produced the lane-2 tables
(CANOE-117/125/136/138). They are not part of the lane-2 PR; this branch is
the lane-2 head plus this directory.

Deck: `examples/straka.yaml` with the modifications in
`straka_onestep.make_block` (one-species ideal-moist dry gas, reference
column, hllc, eager, 64x256, dt 0.1 s). Arms: `pert64` (FP64 perturbation
form) and `fp32pert` (FP32 stored departures). Interior cells only.

## Build

    cmake -S . -B build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON \
          -DCMAKE_CUDA_ARCHITECTURES=<sm> -DBUILD_TESTS=ON -DNETCDF=OFF \
          -DPNETCDF=OFF -DUCX=OFF \
          "-DCMAKE_PREFIX_PATH=<torch>;<kintera >= 2.7.4>;<pyharp main>;<pydisort>"
    cmake --build build-cu --parallel --target snap_release snap_cuda_release
    ln -sfn build-cu build
    pip install --no-build-isolation --no-deps --target <pkg> .
    mkdir -p <pkg>/snapy/lib && cp build-cu/lib/libsnap*.so <pkg>/snapy/lib/

kintera 2.7.4 (chengcli/kintera main 4828d4fa) is required by the switch
commit.

## Run (from the checkout root)

    export PYTHONPATH=<pkg>:<pyharp pkg>:<kintera pkg>
    export SNAPY_EXAMPLES=$PWD/examples LANE2_HEAD=$(git rev-parse HEAD)

fp32pert minus pert64 (the "fix-only" column; CPU step 1 and CUDA at
1 step, 1, 10, 100, 300 s):

    CUDA_VISIBLE_DEVICES=0 python tools/c138_repro/straka_c125.py

All five CPU rows instead (about 4-5 minutes with OMP_NUM_THREADS=8):

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 C125_CPU_STEPS=3000 C125_CUDA=0 \
      C125_OUT=straka_c125_cpu.json python tools/c138_repro/straka_c125.py

Storage-only arm (FP64 arithmetic, hydro_u rounded to FP32 after every RK
stage; the yardstick of the item-4 criterion):

    CUDA_VISIBLE_DEVICES=0 python tools/c138_repro/straka_c136_ceiling.py
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 CEILING_DEVICE=cpu \
      CEILING_OUT=straka_c136_ceiling_cpu.json python tools/c138_repro/straka_c136_ceiling.py

t = 0 control (FP64 arm with rho', E' rounded once to FP32 at t = 0; the
old yardstick, recorded only):

    CUDA_VISIBLE_DEVICES=0 python tools/c138_repro/straka_c125_ctrl.py

Each script writes its JSON next to itself (or to `C125_OUT` /
`CEILING_OUT` / `CTRL_OUT`) and prints one `CHK`/`ROW` line per
checkpoint. The item-4 ratio for a row at a time is
`max_abs_diff` (straka_c125) / `max_abs_diff` (straka_c136_ceiling) for the
same row, device and step; the criterion is <= 3 at 1 step, 1, 10 and
100 s on CPU and CUDA (300 s recorded, not gating). The item-3 one-step
bound is `ratio_c125 <= 1` for E' and p' and `ratio_c117 <= 8` for rho'
and theta' at step 1 on both devices (the `E_p_pass_c125` and
`rho_theta_pass_c117_8` flags).

## Expected at this head (max|dE'| J/m3, fix-only | storage-only, ratio)

CUDA: 1 step 9.98e-6 | 8.53e-6 (1.17); 1 s 5.73e-5 | 2.82e-5 (2.03);
10 s 4.82e-4 | 2.81e-4 (1.72); 100 s 3.42e-3 | 2.21e-3 (1.55);
300 s 1.12e-2 | 1.09e-2 (1.03).
CPU: 1 step 1.62e-5 | 8.53e-6 (1.89); 1 s 7.31e-5 | 2.82e-5 (2.59);
10 s 5.74e-4 | 2.81e-4 (2.04); 100 s 3.43e-3 | 2.11e-3 (1.63);
300 s 1.83e-2 | 1.33e-2 (1.38).
The rho', theta' and p' rows follow the same pattern; the worst ratio over
all rows and times is 2.59 (p' at 1 s on CPU). Item-3 one-step ratios,
each relative to its own bound: E'/p' 5.5e-4 (CPU) and 3.4e-4 (CUDA) of
eps32 * max|total| (`ratio_c125`, the bound that gates them); rho' 0.77
(CPU) / 0.64 (CUDA) and theta' 0.73 / 0.64 of 8 eps32 * max|departure|
(`ratio_c117`). The departure-relative E'/p' ratio, 1.28 (CPU) / 0.79
(CUDA), is recorded only (`ratio_c117` of those rows); it is not the
item-3 criterion for E'/p'.
The Straka deck has one species, so the kintera switch commit is bitwise
with the fix-only commit on every row.
