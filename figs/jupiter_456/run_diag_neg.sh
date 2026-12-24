#!/bin/bash
W=$WS; Q=$W/aam/jupiter_456; PK=$Q/pkg_main456_cu
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
R=$Q/runs_diag/substep_neg; mkdir -p $R; cd /tmp
$PY $Q/jv456.py --deck $Q/decks/sedoff_f15_adv1.yaml --load $W/aam/soundwave/x5trial/state_ctl_day6.pt --arm substep --out $R --max-steps 12 > $R/run.log 2>&1 < /dev/null; echo "DIAG_RC $?" >> $R/run.log
