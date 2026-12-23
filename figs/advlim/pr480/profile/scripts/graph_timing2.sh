#!/bin/bash
# Extra for the cost question: the same JW06 C48 FP64 filtered deck under cuda-graph (strict) at 6da3c4f0 and the final head, 1 model day, 3 more alternating pairs (3-5). Marker GT2_*.
W=$WS; Q=$W/aam/advlim470/pr480; P=$Q/prof; VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
RS=$W/aam/jw06earth/run_s9/state_d09.pt; D=$P/run_jw06_nvtx.py; INTG='{"implicit-scheme": 9, "cfl": 1.5, "execution": "cuda-graph", "execution-strict": true}'; DYN='{"acoustic-filter": true}'
echo "GT2_START $(date -u +%FT%TZ)"
for rep in 3 4 5; do for h in 6da3c4f0:$Q/pkg_480_6da3_cu final:$Q/pkg_480_cu; do n=${h%%:*}; pkg=${h#*:}
  cd /tmp && PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $RS --out $P/out/graph_${n}_r$rep --days 1 --dump-hours 1000 --integration "$INTG" --dynamics "$DYN" > $P/logs/graph_${n}_r$rep.log 2>&1; rc=$?; echo "GT2_RUN $n r$rep rc=$rc $(grep -E '^\{"steps"' $P/logs/graph_${n}_r$rep.log | tail -1 | cut -c1-150)"; [ $rc -ne 0 ] && grep -m2 -iE 'error|strict|refus' $P/logs/graph_${n}_r$rep.log | cut -c1-200
done; done
echo "GT2_DONE $(date -u +%FT%TZ)"
