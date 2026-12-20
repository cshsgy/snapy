#!/bin/bash
# X5 f probe runs, one GPU job at a time. Usage: run_x5f.sh <arm names...>
W=/home/sam/.local/share/slack-agents/ziwei/workspace; X=$W/aam/soundwave/x5f; T=$W/dev/snapy-m6b; KP=$W/aam/k341/pkg_pip2614
SP=$W/.venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$T/build-cu/lib:$SP/netcdf4.libs:$KP/kintera/lib:$SP/torch/lib:$LD_LIBRARY_PATH
export DEVICE=cuda DEVICE_ID=0 X5F_STEPS=${X5F_STEPS:-10} X5F_SUBSTEPS=${X5F_SUBSTEPS:-50}
BIN=$T/build-cu/bin/x5f_probe.release
for arm in "$@"; do
  R=$X/runs/$arm; mkdir -p $R; cd $R || exit 1
  cp $X/decks/$arm.yaml $R/deck.yaml; for f in $KP/kintera/data/*; do ln -sf $f $R/; done  # kintera resources (nasa9.dat) are looked up in cwd
  echo "X5F_START $arm $(date -u +%FT%TZ) head=$(git -C $T rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')"
  timeout 900 $BIN -i $R/deck.yaml > $R/run.log 2>&1 < /dev/null; rc=$?
  echo "X5F_DONE $arm $(date -u +%FT%TZ) exit=$rc"; echo $rc > $R/exit_code
  grep -E '^STAGES|^SUBSTEP|^blocks=' $R/run.log
done
echo "X5F_CHAIN_DONE $(date -u +%FT%TZ)"
