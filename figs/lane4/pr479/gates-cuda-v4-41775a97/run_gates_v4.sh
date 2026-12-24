#!/bin/bash
# Jiachen's gate-3 revision rerun on CUDA (ROUND-2 1798149397): driver gates_419_v4.py at 41775a97 (tools/lane4 on 6f3a89f1), snapy = pkg_479 (CUDA build of 6f3a89f1), bound fixture x 4 arms + control + the two examples. Markers GV4_*.
W=$WS; L=$W/aam/lane4c; G=$W/dev/lane4-gates/tools/lane4; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; PY=$W/.venv/bin/python
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$L/pkg_479:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
cd $G && mkdir -p out; echo "GV4_START $(date -u +%FT%TZ) commit=$(git -C $G rev-parse HEAD) snapy=$($PY -c 'import snapy; print(snapy.__file__)') torch=$($PY -c 'import torch; print(torch.__version__)') pyharp=$($PY -c 'import pyharp; print(pyharp.__version__)') kintera=$($PY -c 'import kintera; print(kintera.__version__)')"
run() { local name=$1; shift; $PY "$@" > $L/logs/gv4_$name.log 2>&1; echo "GV4_RUN $name rc=$? $(tail -1 $L/logs/gv4_$name.log | cut -c1-150)"; }
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do run bound_$arm gates_419_v4.py --snapy ../.. --arm $arm --device cuda --fixture bound --out out/v4_bound_$arm.json; done
run bound_control gates_419_v4.py --snapy ../.. --arm keyon32 --device cuda --fixture bound --no-bound --out out/v4_bound_control.json
for arm in keyon32 keyoff64 keyon64; do run examples_$arm gate3_limiter_examples.py --snapy ../.. --arm $arm --device cuda --out out/examples_$arm.json; done
run examples_cpu_keyoff64 gate3_limiter_examples.py --snapy ../.. --arm keyoff64 --device cpu --out out/examples_cpu_keyoff64.json
echo "GV4_DONE $(date -u +%FT%TZ)"
