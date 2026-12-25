#!/bin/bash
W=$WS; T=$W/dev/snapy-484; Q=$W/aam/r454/b495
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$KP:$HP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL
cd $T
echo "R454_BUILD_START $(date -u +%FT%TZ) $(git rev-parse HEAD)"
nice -n 10 cmake --build build-nc -j 16 > $Q/build_nc.log 2>&1; rc=$?
echo "rc=$rc" > $Q/build.rc
echo "R454_BUILD_END $(date -u +%FT%TZ) rc=$rc"
[ $rc -ne 0 ] && grep -m5 -E ' error|Error' $Q/build_nc.log | cut -c1-300
