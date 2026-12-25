#!/bin/bash
W=$WS; Q=$W/aam/r454/b495
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$KP:$HP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 KEYOFF_ARMS=moistvic
cd /tmp && timeout 1200 python $Q/keyoff_cuda.py > $Q/logs/keyoff_moist.log 2>&1; echo "R454_KEYOFF_MOIST rc=$?"; grep -E '^(RUN|COMPARE|DRIVER)' $Q/logs/keyoff_moist.log | sed 's/^/R454_KEYOFF_MOIST_LINE /'
