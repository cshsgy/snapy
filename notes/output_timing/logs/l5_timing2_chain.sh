#!/bin/bash
# CANOE-109 (1) in the "same run" form: NetCDF float32 + BP5 float32 as two streams of one run (then a three-stream
# run with SST for information), on GPU0, with the packaged SST build (aam/output/pkg_sst, dev/snapy-sst 94cd758e).
W=/home/sam/.local/share/slack-agents/ziwei/workspace; E=$W/aam/output; T=$W/dev/snapy-sst; PKG=$E/pkg_sst
KP=$W/aam/pert/pkg_kintera_cu274; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; PP=$W/aam/w1x/pkg_pyharp_main:$KP
LOG=$E/l5_timing2_chain.log; JSON=$E/l5_timing2.json
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=$E/adios2/install/lib:$NCL PYTHONPATH=$PKG:$PP CUDA_VISIBLE_DEVICES=0 SNAPY_EXAMPLES=$T/examples
echo "TIM2_START $(date -u +%FT%TZ) pkg=$(cd $T && git rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" >> $LOG
rm -f $JSON
for arms in netcdf,bp5 netcdf,bp5,sst; do
  tag=${arms//,/_}
  cd $T && timeout 2400 $W/.venv/bin/python $E/l5_timing2.py --arms $arms --nx1 1024 --nx2 4096 --out /tmp/l5tim2/$tag --json $JSON > $E/l5_timing2_$tag.log 2>&1
  echo "RUN_${tag}_EXIT=$? $(date -u +%FT%TZ)" >> $LOG
  grep -E "^netcdf|C109|Error|error|out of memory|Traceback" $E/l5_timing2_$tag.log | head -5 | cut -c1-400 >> $LOG
  echo "FILES_${tag}=$(ls /tmp/l5tim2/$tag 2>/dev/null | wc -l) $(du -sh /tmp/l5tim2/$tag 2>/dev/null | cut -f1)" >> $LOG
  rm -rf /tmp/l5tim2/$tag
done
echo "TIM2_DONE $(date -u +%FT%TZ)" >> $LOG
