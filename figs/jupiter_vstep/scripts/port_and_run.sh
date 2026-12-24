#!/bin/bash
# Waits for the main library build (JV_BUILD_DONE), ports my Stage 1 driver onto main as examples/jvstep.cpp (my own code), reconfigures,
# builds ONLY the jvstep.release target, then runs the arm chain. Markers JV_PORT_*. One cmake --build at a time in dev/snapy-main-ebd8/build-cu.
W=$WS; Q=$W/aam/jupiter_vstep; T=$W/dev/snapy-main-ebd8; L=$Q/logs
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL
echo "JV_PORT_START $(date -u +%FT%TZ)"
w=0; until grep -q '^JV_BUILD_DONE' $Q/logs_build_main.log 2>/dev/null; do sleep 30; w=$((w+30)); [ $w -ge 5400 ] && { echo "JV_PORT_WAIT_TIMEOUT ${w}s"; exit 2; }; done
grep -q 'JV_BUILD_CU_EXIT=0' $Q/logs_build_main.log || { echo "JV_PORT_ABORT library build failed"; exit 1; }
echo "JV_PORT_BUILD_SEEN $(date -u +%FT%TZ) after ${w}s"
cp $Q/driver/stage1_x1.cpp $T/examples/jvstep.cpp
grep -q 'setup_problem(jvstep)' $T/examples/CMakeLists.txt || printf 'setup_problem(jvstep)\ntarget_sources(jvstep.${buildl} PRIVATE command_line.cpp)\n' >> $T/examples/CMakeLists.txt
cd $T && cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $L/cfg_jvstep.log 2>&1; echo "JV_PORT_CFG_EXIT=$?"
nice -n 10 cmake --build $T/build-cu -j 8 --target jvstep.release > $L/build_jvstep.log 2>&1; rc=$?; echo "JV_PORT_BUILD_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m8 -E 'error' $L/build_jvstep.log | cut -c1-200; exit 1; }
ls -la $T/build-cu/bin/jvstep.release | cut -c1-120; echo "JV_PORT_DONE $(date -u +%FT%TZ)"
cd $Q && ./run_jv.sh ctl045 f15_sedon_adv1 f15_sedon_adv1.25 f15_sedon_adv1.5 f15_sedon_adv2 f15_sedoff_adv1 f15_sedoff_adv1.25 f15_sedoff_adv1.5 f15_sedoff_adv2 > $Q/logs_run_jv.log 2>&1; echo "JV_PORT_CHAIN_EXIT=$? $(date -u +%FT%TZ)"
