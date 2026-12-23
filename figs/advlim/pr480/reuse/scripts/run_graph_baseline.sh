#!/bin/bash
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480; TM=$W/dev/snapy-main8a
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0; mkdir -p $Q/results $Q/logs
echo "GRAPHBASE_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
for f in on off; do
  cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python $Q/graph_count_filter.py --snapy $T --filter $f --steps 20 --device cuda --out $Q/results/graph_head_$f.json > $Q/logs/graph_head_$f.log 2>&1; echo "RUN graph_head_$f exit=$? $(grep FILTERGRAPH $Q/logs/graph_head_$f.log)"
  cd /tmp && PYTHONPATH=$W/aam/lane4c/479/pkg_main8a_cu:$HP:$KP $VENV/bin/python $Q/graph_count_filter.py --snapy $T --filter $f --steps 20 --device cuda --out $Q/results/graph_main_$f.json > $Q/logs/graph_main_$f.log 2>&1; echo "RUN graph_main_$f exit=$? $(grep FILTERGRAPH $Q/logs/graph_main_$f.log)"
done
echo "GRAPHBASE_DONE $(date -u +%FT%TZ)"
