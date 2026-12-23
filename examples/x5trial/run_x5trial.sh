#!/bin/bash
# X5 B trial runs, one GPU job at a time. Usage: run_x5trial.sh <arm names...>; env SEAM=substep|stage (default substep)
W=${SNAPY_WORK:?set SNAPY_WORK to the workspace root}; X=$W/aam/soundwave/x5trial; T=$W/dev/snapy-m6b; KP=$W/aam/k341/pkg_pip2614
SP=$W/.venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$T/build-cu/lib:$SP/netcdf4.libs:$KP/kintera/lib:$SP/torch/lib:$LD_LIBRARY_PATH
export DEVICE=cuda DEVICE_ID=0
SEAM=${SEAM:-substep}; [ "$SEAM" = substep ] && export SNAPY_MULTIRATE_SEAM_RECONCILE=substep
BIN=$T/build-cu/bin/x5trial.release
for arm in "$@"; do
  R=$X/runs/$arm; mkdir -p $R; cd $R || exit 1
  cp $X/decks/${arm%%@*}.yaml $R/deck.yaml; for f in $KP/kintera/data/*; do ln -sf $f $R/; done
  echo "X5T_START $arm $(date -u +%FT%TZ) head=$(git -C $T rev-parse --short HEAD) seam=$SEAM gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')"
  timeout 1800 $BIN -i $R/deck.yaml > $R/run.log 2>&1 < /dev/null; rc=$?
  echo "X5T_DONE $arm $(date -u +%FT%TZ) exit=$rc"; echo $rc > $R/exit_code
  grep -E '^blocks=|^STAGES|^SUMMARY|^ABORT' $R/run.log; grep -c '^REDO' $R/run.log | sed 's/^/redo_lines=/'
done
echo "X5T_CHAIN_DONE $(date -u +%FT%TZ)"
