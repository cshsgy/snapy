#!/bin/bash
# Jiachen's 13 gate runs on CUDA (ROUND-2 1798147501): branch lane4/r2-1-gates at 8a34f9e7 (tools/lane4 on 6f3a89f1), snapy = pkg_479 (CUDA build of 6f3a89f1). Markers GC_*.
W=$WS; L=$W/aam/lane4c; G=$W/dev/lane4-gates/tools/lane4; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; PY=$W/.venv/bin/python
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$L/pkg_479:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
cd $G && mkdir -p out; echo "GC_START $(date -u +%FT%TZ) commit=$(git -C $G rev-parse HEAD) snapy=$($PY -c 'import snapy; print(snapy.__file__)')"
run() { local name=$1; shift; $PY "$@" > $L/logs/gate_$name.log 2>&1; echo "GC_RUN $name rc=$? $(tail -1 $L/logs/gate_$name.log | cut -c1-150)"; }
for arm in keyon32 keyon32tr32 keyoff64; do
  run moist_$arm gates_l4_rule.py --snapy ../.. --arm $arm --device cuda --steps 100 --deckdir out/decks-moist --out out/moist_$arm.json
  run dry_$arm gates_l4_rule.py --snapy ../.. --arm $arm --device cuda --steps 100 --dry --deckdir out/decks-dry --out out/dry_$arm.json
done
run inv_p10 gates_419_v2.py --snapy ../.. --arm keyon32 --device cuda --wind 10 --out out/inv_p10.json
run inv_m10 gates_419_v2.py --snapy ../.. --arm keyon32 --device cuda --wind -10 --out out/inv_m10.json
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do run bound_$arm gates_419_v2.py --snapy ../.. --arm $arm --device cuda --fixture bound --out out/bound_$arm.json; done
run bound_control gates_419_v2.py --snapy ../.. --arm keyon32 --device cuda --fixture bound --no-bound --out out/bound_control.json
echo "GC_DONE $(date -u +%FT%TZ)"
