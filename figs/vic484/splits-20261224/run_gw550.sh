#!/bin/bash
# The 550 s filter-off step from the 412 s step-20 state with the offset dumps (same diag package as the 412 s and 10 s runs), for the step-1 split Xi asked for (1798150443). Markers GW550_*.
W=$WS; Q=$W/aam/jupiter_456; V=$W/aam/vic484; PK=$Q/pkg_main456_gw
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
D=$V/runs_gw; mkdir -p $D; S20=$(ls $V/runs_xi10/b412_on/saves/state_step0020_cycle120_*.pt | head -1); DK=$Q/decks/native_nofilter_c15.yaml
echo "GW550_START $(date -u +%FT%TZ) libs=$(md5sum $PK/snapy/lib/libsnap_release.so | cut -c1-8)"
for dt in 550; do mkdir -p $D/s$dt/dump; cd /tmp; SNAPY_GW_DUMP=$D/s$dt/dump/gw $PY $Q/jv456.py --deck $DK --arm native --load $S20 --start-cycle 120 --start-t 49422 --force-dt $dt --max-steps 1 --max-retries 0 --dump-flux-cycles 121 --dump-dir $D/s$dt/flux --out $D/s$dt --save-state $D/s$dt/state_end.pt > $D/s$dt/run.log 2>&1 < /dev/null; echo "GW550_RUN s$dt rc=$? steps=$(grep -c '^STEP' $D/s$dt/run.log) dumps=$(ls $D/s$dt/dump | wc -l) $(ls $D/s$dt/dump | head -3 | tr '\n' ' ')"; done
echo "GW550_DONE $(date -u +%FT%TZ)"
