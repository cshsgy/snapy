#!/bin/bash
# lane-4 gates at the revert head 138f74f9 (tree == (a) 4a81816b): CPU NETCDF build -> CPU arms; CUDA build -> CUDA arms x2 with my v3 driver (baseline for (a) alone). Rule driver rerun = arms only, later.
W=$WS; E=$W/aam/lane4c; L=$W/aam/lane4; S=$W/dev/snapy; T=$W/dev/snapy-l4c
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
HEAD=138f74f991b47b7ffe1ac7147d79e92575bf5ac5
echo "CHAINL4C_START $(date -u +%FT%TZ)"
git -C $S fetch -q https://github.com/JiachenLiu-Atmos/snapy.git $HEAD && echo "FETCH ok"
[ -d $T ] || git -C $S worktree add -q --detach $T $HEAD; echo "WT $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree}) vs (a) tree $(git -C $S rev-parse 4a81816bd06f6b0931576c83a90c89a84b394543^{tree})"
git -C $S diff --stat 4a81816bd06f6b0931576c83a90c89a84b394543 $HEAD | tail -4
# --- CPU ---
CUDA_VISIBLE_DEVICES= cmake -S $T -B $T/build-cpu -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DUCX=OFF -DNETCDF=ON -DNETCDF_INCLUDES=$W/aam/deps/netcdf/include -DNETCDF_LIBRARIES=$NCL/libnetcdf-3622e713.so.22 "-DCMAKE_PREFIX_PATH=$PFX" "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--copy-dt-needed-entries -Wl,-rpath-link,$NCL" -DPython3_EXECUTABLE=$VENV/bin/python > $E/logs/cfg_cpu.log 2>&1; rc=$?; echo "CFG_CPU_EXIT=$rc"; [ $rc -ne 0 ] && exit 3
CUDA_VISIBLE_DEVICES= nice -n 10 cmake --build $T/build-cpu -j 20 > $E/logs/build_cpu.log 2>&1; rc=$?; echo "BUILD_CPU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E 'error' $E/logs/build_cpu.log; exit 4; }
cd $T; ln -sfn $NCL/libnetcdf-3622e713.so.22 build-cpu/lib/libnetcdf.so; ln -sfn build-cpu build; rm -rf build-cpu/lib.linux-* build-cpu/temp.linux-*; rm -rf $E/pkg_l4c_cpu
CUDA_VISIBLE_DEVICES= $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $E/pkg_l4c_cpu . > $E/logs/pkg_cpu.log 2>&1; echo "PIP_CPU_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH=$E/pkg_l4c_cpu:$HP:$KP $VENV/bin/python -c 'import snapy; print("PKGL4CCPU_IMPORT_OK")'
for arm in keyoff64 keyon32 keyon32tr32; do CUDA_VISIBLE_DEVICES= PYTHONPATH=$E/pkg_l4c_cpu:$HP:$KP $VENV/bin/python $L/gates_l4.py --snapy $T --arm $arm --device cpu --steps 100 --deckdir $L/decks --out $E/results/${arm}_cpu.json > $E/logs/run_${arm}_cpu.log 2>&1; echo "ARM $arm cpu exit=$? $(grep L4GATES_RESULT $E/logs/run_${arm}_cpu.log)"; done
echo "CPU_ARMS_DONE $(date -u +%FT%TZ)"
# --- CUDA ---
cd $T; cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $E/logs/cfg_cu.log 2>&1; rc=$?; echo "CFG_CU_EXIT=$rc"; [ $rc -ne 0 ] && exit 5
nice -n 10 cmake --build $T/build-cu -j 20 > $E/logs/build_cu.log 2>&1; rc=$?; echo "BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E 'error' $E/logs/build_cu.log; exit 6; }
mkdir -p $T/build-cu/lib; ln -sfn $NCL/libnetcdf-3622e713.so.22 $T/build-cu/lib/libnetcdf.so; cd $T; ln -sfn build-cu build; rm -rf build-cu/lib.linux-* build-cu/temp.linux-*; rm -rf $E/pkg_l4c_cu
$VENV/bin/python -m pip install --no-build-isolation --no-deps --target $E/pkg_l4c_cu . > $E/logs/pkg_cu.log 2>&1; echo "PIP_CU_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$E/pkg_l4c_cu:$HP:$KP $VENV/bin/python -c 'import snapy, torch; print("PKGL4CCU_IMPORT_OK", torch.cuda.is_available())'
for run in 1 2; do for arm in keyoff64 keyon32 keyon32tr32; do CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$E/pkg_l4c_cu:$HP:$KP $VENV/bin/python $L/gates_l4.py --snapy $T --arm $arm --device cuda --steps 100 --deckdir $L/decks --out $E/results/${arm}_cuda_run$run.json > $E/logs/run_${arm}_cuda_run$run.log 2>&1; echo "ARM $arm cuda run$run exit=$? $(grep L4GATES_RESULT $E/logs/run_${arm}_cuda_run$run.log)"; done; done
echo "CHAINL4C_DONE $(date -u +%FT%TZ)"
