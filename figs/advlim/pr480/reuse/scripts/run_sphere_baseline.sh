#!/bin/bash
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0; mkdir -p $Q/results $Q/logs $Q/states
echo "SPHEREBASE_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
for f in on off; do for arm in keyon64; do
  cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python $Q/graph_count_sphere_filter.py --snapy $T --arm $arm --filter $f --steps 10 --out $Q/results/sphere_head_${f}_$arm.json --state-out $Q/states/sphere_head_${f}_$arm.pt > $Q/logs/sphere_head_${f}_$arm.log 2>&1; echo "RUN sphere_head_${f}_$arm exit=$? $(grep -E 'L4SEAM_RESULT' $Q/logs/sphere_head_${f}_$arm.log)"
  cd /tmp && PYTHONPATH=$W/aam/lane4c/479/pkg_main8a_cu:$HP:$KP $VENV/bin/python $Q/graph_count_sphere_filter.py --snapy $T --arm $arm --filter $f --steps 10 --out $Q/results/sphere_main_${f}_$arm.json --state-out $Q/states/sphere_main_${f}_$arm.pt > $Q/logs/sphere_main_${f}_$arm.log 2>&1; echo "RUN sphere_main_${f}_$arm exit=$? $(grep -E 'L4SEAM_RESULT' $Q/logs/sphere_main_${f}_$arm.log)"
done; done
echo "SPHEREBASE_DONE $(date -u +%FT%TZ)"
