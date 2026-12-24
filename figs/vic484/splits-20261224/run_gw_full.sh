#!/bin/bash
# Full-row flux dumps (JV_DUMP_ALL_ROWS=1: all rows of icorr.du0/corr/mass_corr) for the species-cut check (Jiheng 1798153386): the 412 s and 550 s steps from the step-20 state and cycle 76 at 412 s; plus Xi's dt ladder for cycle 76 (501, 300, 250 s, filter off) from the cycle-75 save. Markers GWF_*.
W=$WS; Q=$W/aam/jupiter_456; V=$W/aam/vic484; PK=$Q/pkg_main456_gw
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0 JV_DUMP_ALL_ROWS=1
D=$V/runs_gwf; mkdir -p $D; S20=$(ls $V/runs_xi10/b412_on/saves/state_step0020_cycle120_*.pt | head -1); S75=$(ls $V/runs_single/f15_rerun/saves/state_step0005_cycle75_*.pt | head -1); T75=$(basename $S75 .pt | sed 's/.*_t//'); DK=$Q/decks/native_nofilter_c015.yaml; [ -f $DK ] || DK=$Q/decks/native_nofilter_c15.yaml
echo "GWF_START $(date -u +%FT%TZ) deck=$(basename $DK)"
run() { local name=$1 load=$2 sc=$3 st=$4 dt=$5 cyc=$6; mkdir -p $D/$name/dump; cd /tmp; SNAPY_GW_DUMP=$D/$name/dump/gw $PY $Q/jv456.py --deck $DK --arm native --load $load --start-cycle $sc --start-t $st --force-dt $dt --max-steps 1 --max-retries 0 --dump-flux-cycles $cyc --dump-dir $D/$name/flux --out $D/$name --save-state $D/$name/state_end.pt --trace-column 3,46,40,52,62 > $D/$name/run.log 2>&1 < /dev/null; echo "GWF_RUN $name rc=$? steps=$(grep -c '^STEP' $D/$name/run.log) redo=$(grep -c '^REDO' $D/$name/run.log) $(grep '^TRACE' $D/$name/run.log | tail -1 | grep -o 'L57:[^ ]*' | cut -c1-80)"; }
run s412 $S20 120 49422 412 121
run s550 $S20 120 49422 550 121
for dt in 412 501 300 250; do run c76_$dt $S75 75 $T75 $dt 76; done
echo "GWF_DONE $(date -u +%FT%TZ)"
