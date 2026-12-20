#!/bin/bash
# Stage 1 X1 arms, sequentially, one GPU job at a time. Usage: run_chain.sh a b c ...  (env STAGE1_NLIM overrides nlim for preflights)
W=/home/sam/.local/share/slack-agents/ziwei/workspace; S=$W/aam/soundwave/stage1; T=$W/dev/snapy-pr446; P=$W/aam/pert; KP=$P/pkg_kintera_cu274
SP=$W/.venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$T/build-nc/lib:$SP/netcdf4.libs:$KP/kintera/lib:$SP/torch/lib:$LD_LIBRARY_PATH
BIN=$T/build-nc/bin/stage1_x1.release
export DEVICE=${DEVICE:-cuda} DEVICE_ID=${DEVICE_ID:-0}   # layout device comes from env (layout.cpp L389-390), not the deck
export STAGE1_POS_CENSUS=1 STAGE1_CHEMISTRY=${STAGE1_CHEMISTRY:-0}
for arm in "$@"; do
  R=${STAGE1_RUNS:-$S/runs}/$arm; mkdir -p $R; cd $R || exit 1
  DECK=$S/decks/x1_$arm.yaml
  if [ -n "$STAGE1_NLIM" ]; then sed "s/  nlim: -1/  nlim: $STAGE1_NLIM/" $DECK > $R/deck.yaml; else cp $DECK $R/deck.yaml; fi
  echo "ARM_START $arm $(date -u +%FT%TZ) lib=e016c954+census driver=$(git -C $T rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')"
  STAGE1_SUMMARY=$R/summary.json STAGE1_DIAG_EVERY=${STAGE1_DIAG_EVERY:-5} $BIN -i $R/deck.yaml > $R/run.log 2>&1 < /dev/null; rc=$?
  echo "ARM_DONE $arm $(date -u +%FT%TZ) exit=$rc"; echo $rc > $R/exit_code
  grep -E '^SUMMARY' $R/run.log | tail -1
done
echo "CHAIN_DONE $(date -u +%FT%TZ)"
