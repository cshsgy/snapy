#!/bin/bash
WS=${WS:?set WS to the workspace root}
# timing runs on the L40S, one at a time (Xi 1798012385): JW06 C48 FP64 scheme 9 from state_d09.pt, 1 model day, no dumps in the timed loop, 3 repeats per case
W=$WS; E=$W/aam/advlim470; J=$W/aam/jw06trial
source $W/aam/jw06earth/env.sh; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main
R=$W/aam/jw06earth/run_s9/state_d09.pt; PY=$VENV/bin/python; D=$W/aam/jw06trial/run_jw06_trial.py; cd /tmp
run() { pkg=$1; name=$2; shift 2; echo "RUN_START $name $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1)"
  PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $R --out $E/runs/$name --days 1 --dump-hours 1000 "$@" > $E/runs/$name.log 2>&1; rc=$?
  echo "RUN_DONE $name rc=$rc $(date -u +%FT%TZ) $(grep -E '^\{"steps"' $E/runs/$name.log | tail -1 | cut -c1-300)"; }
MAIN=$W/aam/r453/pkg_f12d_cu; FIX=$E/pkg_470fix_cu; P450=$E/pkg_450_cu; FON=$E/pkg_470on450_cu
CTL='{"implicit-scheme": 9}'; FLT='{"implicit-scheme": 9, "cfl": 1.5}'; AF='{"acoustic-filter": true}'
echo "RUNS_START $(date -u +%FT%TZ) main=$(ls $MAIN/snapy/lib 2>/dev/null | head -1)"
for rep in 1 2 3; do
  run $MAIN main_ctl_r$rep --integration "$CTL"
  run $MAIN main_filt15_r$rep --dynamics "$AF" --integration "$FLT"
  [ -d $FIX/snapy ] && run $FIX fix_filt15_r$rep --dynamics "$AF" --integration "$FLT"
  [ -d $P450/snapy ] && run $P450 p450_ctl_r$rep --integration "$CTL"
  [ -d $P450/snapy ] && run $P450 p450_filt15_r$rep --dynamics "$AF" --integration "$FLT"
  [ -d $FON/snapy ] && run $FON fixon450_filt15_r$rep --dynamics "$AF" --integration "$FLT"
done
for f in $E/runs/*/summary.json; do echo "SUMMARY $(basename $(dirname $f)) $(cut -c1-400 $f | tr -d '\n')"; done
echo "CHAIN470_RUNS_DONE $(date -u +%FT%TZ)"
