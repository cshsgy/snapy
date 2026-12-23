#!/bin/bash
# Longer idle-GPU timing after run_pre_fix_extra.sh: sphere 50 steps, head/main alternating, 3 repeats, four arms (keyon32 once: ~1 s/step at head).
W=$WS; Q=$W/aam/lane4c/479; T=$W/dev/snapy-479; TM=$W/dev/snapy-main29
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
R=$Q/results/prefix; mkdir -p $R $Q/logs/prefix
until grep -q PREFIX_DONE $Q/logs_prefix.log; do sleep 20; done
echo "IDLELONG_START $(date -u +%FT%TZ)"
py() { local pkg=$1 tag=$2; shift 2; cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/$pkg:$HP:$KP $VENV/bin/python $Q/seam_state_l4.py "$@" > $Q/logs/prefix/$tag.log 2>&1; echo "RUN $tag exit=$? $(grep -h L4SEAM_RESULT $Q/logs/prefix/$tag.log | tail -1)"; }
for r in 1 2 3; do for arm in keyon64 keyon32tr32 keyoff64; do
  py pkg_479_cu seam_long_head_${arm}_r$r --snapy $T --arm $arm --steps 50 --out $R/seam_long_head_${arm}_r$r.json
  py pkg_main29_cu seam_long_main_${arm}_r$r --snapy $TM --arm $arm --steps 50 --out $R/seam_long_main_${arm}_r$r.json
done; done
py pkg_479_cu seam_long_head_keyon32_r1 --snapy $T --arm keyon32 --steps 50 --out $R/seam_long_head_keyon32_r1.json
py pkg_main29_cu seam_long_main_keyon32_r1 --snapy $TM --arm keyon32 --steps 50 --out $R/seam_long_main_keyon32_r1.json
echo "IDLELONG_DONE $(date -u +%FT%TZ)"
