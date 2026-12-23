#!/bin/bash
# Third long band run on CUDA (matches Jiheng's 1798043986 third run): filter ON at the filter-off step (cfl 0.5), 6000 steps, to separate the filter from the step size.
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0
until grep -q R480LONG_DONE $Q/logs_run480_long.log 2>/dev/null; do sleep 30; done
echo "R480LONG2_START $(date -u +%FT%TZ)"
cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python $Q/band_long.py --snapy $T --filter on --cfl 0.5 --steps 6000 --watch 20,192,300,900,1000,2000,3000,6000 --device cuda --out $Q/results/band_long_on_cfl05.json > $Q/logs/band_long_on_cfl05.log 2>&1; echo "RUN band_long_on_cfl05 exit=$? $(grep -E 'BANDLONG|retry' $Q/logs/band_long_on_cfl05.log | tail -1 | cut -c1-700)"
echo "R480LONG2_DONE $(date -u +%FT%TZ)"
