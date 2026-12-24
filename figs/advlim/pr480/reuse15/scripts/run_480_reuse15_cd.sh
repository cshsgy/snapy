#!/bin/bash
# Phases C (cuda-graph strict, 1 model day, 5 alternated pairs) and D (nsys 12 steps, 2 alternated pairs + stats) of the reuse on/off timing,
# run only on an EMPTY card: before each run wait (poll 10 s, up to WAIT_MAX s) until nvidia-smi lists no other compute process; after the run
# re-check and REDO the run (up to 3 tries) if another process was present at either end. Clean results go to results/reuse15/out_cd. Markers R480CD_*.
W=$WS; Q=$W/aam/advlim470/pr480; P=$Q/prof; R=$Q/results/reuse15; O=$R/out_cd; L=$Q/logs/reuse15_cd; mkdir -p $O $L
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
RS=$W/aam/jw06earth/run_s9/state_d09.pt; D=$P/run_jw06_nvtx.py; DYN='{"acoustic-filter": true}'
INTG_E='{"implicit-scheme": 9, "cfl": 1.5}'; INTG_G='{"implicit-scheme": 9, "cfl": 1.5, "execution": "cuda-graph", "execution-strict": true}'
PK_on=$Q/pkg_480_cfl15_cu; PK_off=$Q/pkg_480_noreuse_cu; WAIT_MAX=${WAIT_MAX:-2400}
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " "; }
wait_empty() { local w=0; while [ -n "$(others)" ]; do sleep 10; w=$((w+10)); [ $w -ge $WAIT_MAX ] && { echo "R480CD_WAIT_TIMEOUT $1 after ${w}s others=[$(others)]"; return 1; }; done; [ $w -gt 0 ] && echo "R480CD_WAITED $1 ${w}s"; return 0; }
echo "R480CD_START $(date -u +%FT%TZ)"
# returns 0 when the run was clean (no other process before and after)
tryrun() { local tag=$1 pkg=$2 intg=$3 extra=$4 kind=$5; local t; for t in 1 2 3; do
  wait_empty $tag || return 1; local b="$(others)"
  if [ "$kind" = nsys ]; then
    cd /tmp && PYTHONPATH=$pkg:$HP:$KP nsys profile -t cuda,nvtx --cuda-graph-trace=node --force-overwrite true -o $O/$tag $PY $D --restart $RS --out $O/${tag}_run --dump-hours 1000 --integration "$intg" --dynamics "$DYN" $extra > $L/$tag.log 2>&1; rc=$?
  else
    cd /tmp && PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $RS --out $O/$tag --dump-hours 1000 --integration "$intg" --dynamics "$DYN" $extra > $L/$tag.log 2>&1; rc=$?
  fi
  local a="$(others)"; echo "R480CD_RUN $tag try$t rc=$rc before=[$b] after=[$a] $(grep -E '^\{"steps"' $L/$tag.log | tail -1 | cut -c1-120)"
  if [ $rc -eq 0 ] && [ -z "$b" ] && [ -z "$a" ]; then echo "R480CD_CLEAN $tag"; return 0; fi
  echo "R480CD_REDO $tag (try $t not clean)"; sleep 20
done; echo "R480CD_GAVE_UP $tag"; return 1; }
for rep in 1 2 3 4 5; do for a in on off; do v=PK_$a; tryrun graph_${a}_r$rep ${!v} "$INTG_G" "--days 1" wall; done; done
echo "R480CD_GRAPH_DONE $(date -u +%FT%TZ)"
for rep in 1 2; do for a in on off; do v=PK_$a; n=nsys_${a}_r$rep
  tryrun $n ${!v} "$INTG_E" "--days 5 --max-steps 12" nsys && { nsys stats --report nvtx_kern_sum,cuda_gpu_kern_sum --format csv --force-export true -o $O/stats_$n $O/$n.nsys-rep > $L/stats_$n.log 2>&1; echo "R480CD_STATS $n rc=$? sqlite=$(ls -la $O/$n.sqlite 2>/dev/null | awk '{print $5}')"; }
done; done
echo "R480CD_NSYS_DONE $(date -u +%FT%TZ)"
$PY -I $Q/analyze_reuse15.py $O > $R/analysis_cd.txt 2>&1; echo "R480CD_ANALYSIS rc=$?"; sed 's/^/R480CD_A /' $R/analysis_cd.txt
echo "R480CD_DONE $(date -u +%FT%TZ)"
