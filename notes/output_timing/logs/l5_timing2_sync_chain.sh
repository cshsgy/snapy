#!/bin/bash
# Same-run form (l5_timing2.py) with the MERGED device-synchronize package aam/output/pkg_sst_sync (dist
# snapy-3.2.5.dev5+g763207ac.d20261221, libsnap_release.so imports torch::cuda::synchronize), GPU0; the process cwd is
# a scratch dir so the deck-stem output files land there, not in a source checkout.
W=/home/sam/.local/share/slack-agents/ziwei/workspace; E=$W/aam/output; T=$W/dev/snapy-sst; PKG=$E/pkg_sst_sync
KP=$W/aam/pert/pkg_kintera_cu274; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; PP=$W/aam/w1x/pkg_pyharp_main:$KP
LOG=$E/l5_timing2_sync_chain.log; JSON=$E/l5_timing2_sync.json; CWD=/tmp/l5tim2sync/cwd
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=$E/adios2/install/lib:$NCL PYTHONPATH=$PKG:$PP CUDA_VISIBLE_DEVICES=0 SNAPY_EXAMPLES=$T/examples
DIST=$(basename $(ls -d $PKG/*.dist-info)); LIBSHA=$(sha256sum $PKG/snapy/lib/libsnap_release.so | cut -c1-16)
echo "TIM2S_START $(date -u +%FT%TZ) pkg_dir=$PKG dist=$DIST libsnap_release_sha256=$LIBSHA torch_cuda_synchronize_import=$(nm -D --undefined-only $PKG/snapy/lib/libsnap_release.so | grep -c _ZN5torch4cuda11synchronizeEl) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" >> $LOG
rm -f $JSON
for arms in netcdf,bp5 netcdf,bp5,sst; do
  tag=${arms//,/_}
  cd $CWD && timeout 2400 $W/.venv/bin/python $E/l5_timing2.py --arms $arms --nx1 1024 --nx2 4096 --out /tmp/l5tim2sync/$tag --json $JSON --build-commit "package pkg_sst_sync $DIST (tree that became 94cd758e)" --variant device-synchronize > $E/l5_timing2_sync_$tag.log 2>&1
  echo "RUN_${tag}_EXIT=$? $(date -u +%FT%TZ)" >> $LOG
  grep -E "^netcdf|C109|Error|error|out of memory|Traceback" $E/l5_timing2_sync_$tag.log | head -5 | cut -c1-400 >> $LOG
  echo "FILES_${tag}_cwd=$(ls $CWD | wc -l) $(du -sh $CWD 2>/dev/null | cut -f1)" >> $LOG
  rm -rf /tmp/l5tim2sync/$tag; rm -rf $CWD/*
done
echo "TIM2S_DONE $(date -u +%FT%TZ)" >> $LOG
