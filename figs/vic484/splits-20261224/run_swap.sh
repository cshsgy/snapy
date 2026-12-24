#!/bin/bash
# Xi's input swap (1798152613) on the step-20 state, filter off: (412,412), (550,550), (412 then 550), (550 then 412). Markers SWAP_*.
W=$WS; Q=$W/aam/jupiter_456; V=$W/aam/vic484; PK=$Q/pkg_main456_gw
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
S20=$(ls $V/runs_xi10/b412_on/saves/state_step0020_cycle120_*.pt | head -1); DK=$Q/decks/native_nofilter_c15.yaml; D=$V/runs_swap; mkdir -p $D
echo "SWAP_START $(date -u +%FT%TZ)"
for pair in "412 412" "550 550" "412 550" "550 412"; do set -- $pair; cd /tmp; $PY $V/swap_stages.py --deck $DK --load $S20 --dt0 $1 --dt12 $2 --col 2,9,43 --out $D/s$1_$2 > $D/swap_$1_$2.md 2> $D/swap_$1_$2.err < /dev/null; echo "SWAP_RUN $1 $2 rc=$? $(head -1 $D/swap_$1_$2.md)"; done
echo "SWAP_DONE $(date -u +%FT%TZ)"
