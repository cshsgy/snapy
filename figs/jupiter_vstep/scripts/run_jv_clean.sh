#!/bin/bash
# Clean-card cost reruns for the settling-off arms: waits for JV_RUN_CHAIN_DONE, then (up to WAIT_MAX s) for an EMPTY card, then reruns the
# given arms into runs_clean/<arm> with the same settings; redoes an arm (3 tries) if another process was on the card before or after it.
W=$WS; Q=$W/aam/jupiter_vstep; T=$W/dev/snapy-main-ebd8; BIN=$T/build-cu/bin/jvstep.release
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$T/build-cu/lib:$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
export STAGE1_LOAD_W=$W/aam/soundwave/x5trial/state_ctl_day6.pt STAGE1_DIAG_EVERY=1 STAGE1_MAXU=1 STAGE1_CHEMISTRY=0 STAGE1_MAX_RETRIES=60
WAIT_MAX=${WAIT_MAX:-3600}; others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " "; }
echo "JVC_START $(date -u +%FT%TZ)"
until grep -q '^JV_RUN_CHAIN_DONE' $Q/logs_run_jv.log 2>/dev/null; do sleep 20; done; echo "JVC_CHAIN_SEEN $(date -u +%FT%TZ)"
for arm in "$@"; do R=$Q/runs_clean/$arm; mkdir -p $R; cp $Q/decks/$arm.yaml $R/deck.yaml; cd $R || exit 1
  for t in 1 2 3; do w=0; while [ -n "$(others)" ]; do sleep 15; w=$((w+15)); [ $w -ge $WAIT_MAX ] && { echo "JVC_WAIT_TIMEOUT $arm ${w}s others=[$(others)]"; break 2; }; done; [ $w -gt 0 ] && echo "JVC_WAITED $arm ${w}s"
    b="$(others)"; t0=$(date +%s.%N); STAGE1_SUMMARY=$R/summary.json $BIN -i $R/deck.yaml > $R/run.log 2>&1 < /dev/null; rc=$?; a="$(others)"; t1=$(date +%s.%N)
    echo "JVC_RUN $arm try$t rc=$rc wall=$(python3 -c "print(round($t1-$t0,1))")s before=[$b] after=[$a] $(grep -E '^SUMMARY' $R/run.log | tail -1 | cut -c1-200)"
    if [ $rc -eq 0 ] && [ -z "$b" ] && [ -z "$a" ]; then echo "JVC_CLEAN $arm"; break; fi; echo "JVC_REDO $arm"; sleep 20
  done
done
echo "JVC_DONE $(date -u +%FT%TZ)"
