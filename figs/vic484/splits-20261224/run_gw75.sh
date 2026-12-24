#!/bin/bash
# Cycle 75 and cycle 76 of the native f15 arm, one step each at 412 s with the filter off, from the f15_rerun saves (cycle-74 and cycle-75 states), with the diag package (offset dumps) for the split. Column (3, 46, 40) = the cold cell. Markers GW75_*.
W=$WS; Q=$W/aam/jupiter_456; V=$W/aam/vic484; PK=$Q/pkg_main456_gw
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
D=$V/runs_gw75; mkdir -p $D; DK=$Q/decks/native_nofilter_c045.yaml
echo "GW75_START $(date -u +%FT%TZ) libs=$(md5sum $PK/snapy/lib/libsnap_release.so | cut -c1-8)"
for c in 75 76; do S=$(ls $V/runs_single/f15_rerun/saves/state_step000$((c-71))_cycle$((c-1))_*.pt | head -1); T=$(basename $S .pt | sed 's/.*_t//'); mkdir -p $D/c$c/dump; cd /tmp; SNAPY_GW_DUMP=$D/c$c/dump/gw $PY $Q/jv456.py --deck $DK --arm native --load $S --start-cycle $((c-1)) --start-t $T --force-dt 412 --max-steps 1 --max-retries 0 --dump-flux-cycles $c --dump-dir $D/c$c/flux --out $D/c$c --save-state $D/c$c/state_end.pt --trace-column 3,46,40,52,62 > $D/c$c/run.log 2>&1 < /dev/null; echo "GW75_RUN c$c from $(basename $S) rc=$? steps=$(grep -c '^STEP' $D/c$c/run.log) redo=$(grep -c '^REDO' $D/c$c/run.log) dumps=$(ls $D/c$c/dump | wc -l) $(grep '^TRACE' $D/c$c/run.log | tail -1 | cut -c1-200)"; done
echo "GW75_DONE $(date -u +%FT%TZ)"
