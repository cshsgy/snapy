#!/bin/bash
# limiter-on control rows at caab0612 (Xinyue's ask): keyon64 and keyoff64 with the limiter on, straka deck, 20 steps.
W=$WS; Q=$W/aam/lane4c/479; T=$W/dev/snapy-479
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
echo "GRAPH_LIMON_START $(date -u +%FT%TZ)"
run() { local tag=$1; shift; cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_479_cu:$HP:$KP $VENV/bin/python $Q/graph_count_l4.py --snapy $T --device cuda --steps 20 "$@" --out $Q/results/graph_before_$tag.json > $Q/logs/graph_before_$tag.log 2>&1; echo "RUN graph_before_$tag exit=$? $(grep L4GRAPH_RESULT $Q/logs/graph_before_$tag.log)"; }
run straka_keyon64_limon --deck straka --arm keyon64 --limiter on
run straka_keyoff64_limon --deck straka --arm keyoff64 --limiter on
run straka_keyon32tr32_limon --deck straka --arm keyon32tr32 --limiter on
echo "GRAPH_LIMON_DONE $(date -u +%FT%TZ)"
