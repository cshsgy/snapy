#!/bin/bash
WS=${WS:?set WS to the workspace root}
W=$WS; E=$W/aam/advlim470
source $W/aam/jw06earth/env.sh; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; cd /tmp
for p in main:$W/aam/r453/pkg_f12d_cu fix:$E/pkg_470fix_cu p450:$E/pkg_450_cu fixon450:$E/pkg_470on450_cu; do n=${p%%:*}; pkg=${p#*:}
  echo "PROF_START $n $(date -u +%FT%TZ)"; PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python $E/prof_filter.py $E/prof/$n 20 > $E/prof/$n.log 2>&1; echo "PROF_DONE $n rc=$? $(head -1 $E/prof/$n.log | cut -c1-200)"; done
echo "PROF_ALL_DONE $(date -u +%FT%TZ)"
