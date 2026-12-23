#!/bin/bash
# #480 FP64 retry deck (jihenghu/snapy fp64-retry-deck ecda7510, tools/fp64_retry_deck/fp64_retry_deck.py, sha256 22638f90) on CUDA:
# A. filter on, eager, plain + --split at 386c65a3 (pkg_480_cu) and 6da3c4f0 (pkg_480_6da3_cu); compare like with like.
# B. filter off cfl 0.5: eager vs strict cuda-graph at both heads; compare.  C. strict cuda-graph with the filter on: expected refusal.
W=$WS; Q=$W/aam/advlim470/pr480; R=$Q/retry; S=$R/src/fp64_retry_deck.py
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
echo "RETRY_START $(date -u +%FT%TZ) script_sha256=$(sha256sum $S | cut -c1-16)"
cd /tmp
runit() { tag=$1; pkg=$2; shift 2; PYTHONPATH=$pkg:$HP:$KP $PY $S --device cuda "$@" > $R/logs/$tag.log 2>&1; rc=$?; echo "RETRY_RUN $tag rc=$rc $(grep -E '^(retried columns in total|execution report)' $R/logs/$tag.log | tr '\n' ' ' | cut -c1-230)"; grep -E '^step ' $R/logs/$tag.log | sed -E 's/ sha256.*//' | cut -c1-200; }
cmp() { PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $PY $S --compare "$@" 2>&1 | tail -1 | sed "s#^#RETRY_CMP $(basename $1 .pt) vs $(basename $2 .pt): #"; }
for h in 386c65a3:$Q/pkg_480_cu 6da3c4f0:$Q/pkg_480_6da3_cu; do n=${h%%:*}; pkg=${h#*:}
  runit on_$n $pkg --out $R/out/on_$n.pt
  runit split_$n $pkg --split --out $R/out/split_$n.pt
  runit off_eager_$n $pkg --filter-off --cfl 0.5 --out $R/out/off_eager_$n.pt
  runit off_graph_$n $pkg --filter-off --cfl 0.5 --execution cuda-graph --strict --out $R/out/off_graph_$n.pt
done
runit refusal_386c65a3 $Q/pkg_480_cu --execution cuda-graph --strict; tail -3 $R/logs/refusal_386c65a3.log | cut -c1-200
cmp $R/out/on_6da3c4f0.pt $R/out/on_386c65a3.pt
cmp $R/out/split_6da3c4f0.pt $R/out/split_386c65a3.pt
cmp $R/out/off_eager_386c65a3.pt $R/out/off_graph_386c65a3.pt
cmp $R/out/off_eager_6da3c4f0.pt $R/out/off_graph_6da3c4f0.pt
cmp $R/out/off_eager_6da3c4f0.pt $R/out/off_eager_386c65a3.pt
cmp $R/out/on_386c65a3.pt $R/out/split_386c65a3.pt
echo "RETRY_DONE $(date -u +%FT%TZ)"
