#!/bin/bash
# After run_480.sh (R480_DONE): the band case long on CUDA at 6da3c4f0, filter on (cfl 1.5, 2000 steps) and off (cfl 0.5, 6000 steps =
# same model time; watched at 300/1000/2000 and 900/3000/6000). Marker: R480LONG_DONE.
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0
until grep -q R480_DONE $Q/logs_run480.log 2>/dev/null; do sleep 30; done
echo "R480LONG_START $(date -u +%FT%TZ)"
cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python $Q/band_long.py --snapy $T --filter on --steps 2000 --watch 20,192,300,1000,2000 --device cuda --out $Q/results/band_long_on.json > $Q/logs/band_long_on.log 2>&1; echo "RUN band_long_on exit=$? $(grep BANDLONG $Q/logs/band_long_on.log | cut -c1-600)"
cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python $Q/band_long.py --snapy $T --filter off --steps 6000 --watch 20,192,300,900,1000,2000,3000,6000 --device cuda --out $Q/results/band_long_off.json > $Q/logs/band_long_off.log 2>&1; echo "RUN band_long_off exit=$? $(grep -E 'BANDLONG|retry' $Q/logs/band_long_off.log | tail -1 | cut -c1-700)"
echo "R480LONG_DONE $(date -u +%FT%TZ)"
