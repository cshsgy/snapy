#!/bin/bash
# Split-settling arms, one GPU job at a time, on an EMPTY card: waits for the jupiter_vstep clean reruns (JVC_DONE) and for no other compute
# process (poll 15 s, up to WAIT_MAX s); redoes an arm (3 tries) if another process was on the card before or after. Markers J456B_RUN_*.
# Usage: run_456b.sh arm...  (arms: native_ctl045 native_f15 noop substep semilag; operator arms run with --clamp-negative on; all arms write profiles.json + state)
W=$WS; Q=$W/aam/jupiter_456; PK=$Q/pkg_main456_cu
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
LOAD=$W/aam/soundwave/x5trial/state_ctl_day6.pt; WAIT_MAX=${WAIT_MAX:-5400}; SMOKE=""; [ "$1" = smoke ] && { SMOKE="--max-steps 3"; shift; }
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " "; }
echo "J456B_RUN_START $(date -u +%FT%TZ) smoke=${SMOKE:-no}"
if [ -z "$SMOKE" ]; then until ! pgrep -f "run_45[6]\.sh|run_diag_ne[g]" >/dev/null; do sleep 20; done; fi
for arm in "$@"; do case $arm in native_ctl045|native) deck=$Q/decks/native_ctl045.yaml; mode=native; EXTRA="";; native_f15) deck=$Q/decks/native_f15_adv1.yaml; mode=native; EXTRA="";; noop) deck=$Q/decks/sedoff_f15_adv1.yaml; mode=noop; EXTRA="";; substep|semilag) deck=$Q/decks/sedoff_f15_adv1.yaml; mode=$arm; EXTRA="--clamp-negative on";; *) echo "J456B_RUN_BADARM $arm"; continue;; esac; R=$Q/runs_b${SMOKE:+_smoke}/$arm; mkdir -p $R
  for t in 1 2 3; do w=0; while [ -z "$SMOKE" ] && [ -n "$(others)" ]; do sleep 15; w=$((w+15)); [ $w -ge $WAIT_MAX ] && { echo "J456B_RUN_WAIT_TIMEOUT $arm ${w}s"; break 2; }; done; [ $w -gt 0 ] && echo "J456B_RUN_WAITED $arm ${w}s"
    b="$(others)"; t0=$(date +%s.%N); cd /tmp && $PY $Q/jv456.py --deck $deck --load $LOAD --arm $mode --out $R $SMOKE $EXTRA --save-state $R/state_end.pt > $R/run.log 2>&1 < /dev/null; rc=$?; a="$(others)"; t1=$(date +%s.%N)
    echo "J456B_RUN $arm try$t rc=$rc wall=$(python3 -c "print(round($t1-$t0,1))")s before=[$b] after=[$a] $(grep -E '^SUMMARY' $R/run.log | tail -1 | cut -c1-220)"
    [ $rc -ne 0 ] && { grep -E 'Error|error|Traceback' -A3 $R/run.log | head -12 | sed "s/^/J456B_RUN_ERR $arm /"; [ -n "$SMOKE" ] && break; }
    if [ $rc -eq 0 ] && { [ -n "$SMOKE" ] || { [ -z "$b" ] && [ -z "$a" ]; }; }; then echo "J456B_RUN_CLEAN $arm"; break; fi; echo "J456B_RUN_REDO $arm"; sleep 20
  done
done
echo "J456B_RUN_DONE $(date -u +%FT%TZ)"
