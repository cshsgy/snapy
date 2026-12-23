#!/bin/bash
# seam controls at caab0612 on the L40S: keyon64, keyon32tr32, keyoff64 (keyon32 already run), 10 steps each.
W=$WS; Q=$W/aam/lane4c/479; T=$W/dev/snapy-479
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
echo "SEAM_BEFORE_START $(date -u +%FT%TZ)"
for arm in keyon64 keyon32tr32 keyoff64; do
  cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_479_cu:$HP:$KP $VENV/bin/python $Q/seam_state_l4.py --snapy $T --arm $arm --steps 10 --out $Q/results/seam_before_$arm.json --state-out $Q/states/seam_before_$arm.pt > $Q/logs/seam_before_$arm.log 2>&1; echo "RUN seam_before_$arm exit=$? $(grep L4SEAM_RESULT $Q/logs/seam_before_$arm.log)"
done
echo "SEAM_BEFORE_DONE $(date -u +%FT%TZ)"
