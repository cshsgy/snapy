#!/bin/bash
# The --no-bound controls for the other three scored arms (Xinyue 1798150385: every scored arm needs its own control). Markers GV4B_*.
W=$WS; L=$W/aam/lane4c; G=$W/dev/lane4-gates/tools/lane4; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; PY=$W/.venv/bin/python
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$L/pkg_479:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
cd $G; echo "GV4B_START $(date -u +%FT%TZ) commit=$(git -C $G rev-parse HEAD)"
run() { local name=$1; shift; $PY "$@" > $L/logs/gv4_$name.log 2>&1; echo "GV4B_RUN $name rc=$? $(tail -1 $L/logs/gv4_$name.log | cut -c1-150)"; }
for arm in keyon32tr32 keyon64 keyoff64; do run bound_control_$arm gates_419_v4.py --snapy ../.. --arm $arm --device cuda --fixture bound --no-bound --out out/v4_bound_control_$arm.json; done
echo "GV4B_DONE $(date -u +%FT%TZ)"
