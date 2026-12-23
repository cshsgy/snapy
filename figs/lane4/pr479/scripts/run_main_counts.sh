#!/bin/bash
# main 29df4491 reference counts on the L40S (pkg_main29_cu): graph counts (straka keyon32/keyon64 limiter off, gate keyon32) + seam keyon32/keyon64 10 steps.
W=$WS; Q=$W/aam/lane4c/479; T=$W/dev/snapy-main29
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
echo "MAIN_COUNTS_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
run() { local tag=$1; shift; cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_main29_cu:$HP:$KP $VENV/bin/python $Q/graph_count_l4.py --snapy $T --device cuda --steps 20 "$@" --out $Q/results/graph_main_$tag.json > $Q/logs/graph_main_$tag.log 2>&1; echo "RUN graph_main_$tag exit=$? $(grep L4GRAPH_RESULT $Q/logs/graph_main_$tag.log)"; }
run straka_keyon32_limoff --deck straka --arm keyon32 --limiter off
run straka_keyon64_limoff --deck straka --arm keyon64 --limiter off
run straka_keyoff64_limoff --deck straka --arm keyoff64 --limiter off
run gate_keyon32_limoff --deck gate --arm keyon32 --limiter off
for arm in keyon32 keyon64; do
  cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_main29_cu:$HP:$KP $VENV/bin/python $Q/seam_state_l4.py --snapy $T --arm $arm --steps 10 --out $Q/results/seam_main_$arm.json --state-out $Q/states/seam_main_$arm.pt > $Q/logs/seam_main_$arm.log 2>&1; echo "RUN seam_main_$arm exit=$? $(grep L4SEAM_RESULT $Q/logs/seam_main_$arm.log)"
done
echo "MAIN_COUNTS_DONE $(date -u +%FT%TZ)"
