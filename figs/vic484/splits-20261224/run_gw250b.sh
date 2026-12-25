#!/bin/bash
# Xi's 'second 250 s step': from the end state of the 250 s step of cycle 76 (runs_gwf/c76_250/state_end.pt) one more 250 s step, filter off, with the full-row dumps; compared with the single 501 s step. Markers GW250B_*.
W=$WS; Q=$W/aam/jupiter_456; V=$W/aam/vic484; PK=$Q/pkg_main456_gw
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0 JV_DUMP_ALL_ROWS=1
D=$V/runs_gwf/c76_250b; mkdir -p $D/dump; DK=$Q/decks/native_nofilter_c15.yaml
echo "GW250B_START $(date -u +%FT%TZ)"
cd /tmp; SNAPY_GW_DUMP=$D/dump/gw $PY $Q/jv456.py --deck $DK --arm native --load $V/runs_gwf/c76_250/state_end.pt --start-cycle 76 --start-t 40559 --force-dt 250 --max-steps 1 --max-retries 0 --dump-flux-cycles 77 --dump-dir $D/flux --out $D --save-state $D/state_end.pt --trace-column 3,46,40,52,62 > $D/run.log 2>&1 < /dev/null; echo "GW250B_RUN rc=$? steps=$(grep -c '^STEP' $D/run.log) redo=$(grep -c '^REDO' $D/run.log) $(grep '^TRACE' $D/run.log | tail -1 | grep -o 'L57:[^ ]*' | cut -c1-80)"
echo "GW250B_DONE $(date -u +%FT%TZ)"
