#!/bin/bash
# After the census fix: rebuild only jvstep.release (one build), then run the arm chain. Markers JV_FIX_*.
W=$WS; Q=$W/aam/jupiter_vstep; T=$W/dev/snapy-main-ebd8; L=$Q/logs
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL
echo "JV_FIX_START $(date -u +%FT%TZ)"
nice -n 10 cmake --build $T/build-cu -j 8 --target jvstep.release > $L/build_jvstep2.log 2>&1; rc=$?; echo "JV_FIX_BUILD_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m8 -E 'error' $L/build_jvstep2.log | cut -c1-200; exit 1; }
ls -la $T/build-cu/bin/jvstep.release | cut -c1-120; echo "JV_FIX_DONE $(date -u +%FT%TZ)"
cd $Q && ./run_jv.sh ctl045 f15_sedon_adv1 f15_sedon_adv1.25 f15_sedon_adv1.5 f15_sedon_adv2 f15_sedoff_adv1 f15_sedoff_adv1.25 f15_sedoff_adv1.5 f15_sedoff_adv2 > $Q/logs_run_jv.log 2>&1; echo "JV_FIX_CHAIN_EXIT=$? $(date -u +%FT%TZ)"
