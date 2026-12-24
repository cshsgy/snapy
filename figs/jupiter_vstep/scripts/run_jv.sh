#!/bin/bash
# Jupiter vertical-step-limit arms, one GPU job at a time, from the control's day-6 state. Usage: run_jv.sh arm1 arm2 ...
# Env per run: STAGE1_LOAD_W (the dump), STAGE1_DIAG_EVERY=1 (bound diagnostics every step), STAGE1_MAXU=1, STAGE1_CHEMISTRY=0 (kinetics off, as in the Stage 1 chain),
# STAGE1_MAX_RETRIES (default 60 -> stop early when a case breaks). GPU occupancy (other pids) logged before/after each run. Markers JV_RUN_*.
W=$WS; Q=$W/aam/jupiter_vstep; T=$W/dev/snapy-main-ebd8; BIN=$T/build-cu/bin/jvstep.release
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$T/build-cu/lib:$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
export STAGE1_LOAD_W=$W/aam/soundwave/x5trial/state_ctl_day6.pt STAGE1_DIAG_EVERY=1 STAGE1_MAXU=1 STAGE1_CHEMISTRY=${STAGE1_CHEMISTRY:-0} STAGE1_MAX_RETRIES=${STAGE1_MAX_RETRIES:-60}
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " "; }
echo "JV_RUN_CHAIN_START $(date -u +%FT%TZ) bin_sha=$(sha256sum $BIN | cut -c1-16) load=$(sha256sum $STAGE1_LOAD_W | cut -c1-16)"
for arm in "$@"; do R=$Q/runs/$arm; mkdir -p $R; cp $Q/decks/$arm.yaml $R/deck.yaml; cd $R || exit 1
  b="$(others)"; t0=$(date +%s.%N)
  STAGE1_SUMMARY=$R/summary.json $BIN -i $R/deck.yaml > $R/run.log 2>&1 < /dev/null; rc=$?
  a="$(others)"; t1=$(date +%s.%N)
  echo "JV_RUN $arm rc=$rc wall=$(python3 -c "print(round($t1-$t0,1))")s before=[$b] after=[$a] $(grep -E '^SUMMARY' $R/run.log | tail -1 | cut -c1-200)"
  grep -E '^(ABORT|REDO)' $R/run.log | head -3 | sed "s/^/JV_RUN_NOTE $arm /"
  echo "JV_RUN_BOUNDS $arm $(grep -E '^DIAG' $R/run.log | awk '{print $5}' | sort | uniq -c | tr '\n' ' ')"
done
echo "JV_RUN_CHAIN_DONE $(date -u +%FT%TZ)"
