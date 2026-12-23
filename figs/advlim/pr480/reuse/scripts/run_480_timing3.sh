#!/bin/bash
# #480 three-way timing in one session: main 8ae4aab0 (pkg_main8a_cu) / 6da3c4f0 (pkg_480_6da3_cu) / reuse 386c65a3 (pkg_480_cu); JW06 C48 FP64 scheme 9 filter cfl 1.5, 1 model day, 3 alternating repeats; marker R480T3_DONE.
W=$WS; Q=$W/aam/advlim470/pr480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
RS=$W/aam/jw06earth/run_s9/state_d09.pt; D=$W/aam/jw06trial/run_jw06_trial.py; mkdir -p $Q/runs_reuse; PY=$VENV/bin/python
echo "R480T3_START $(date -u +%FT%TZ) reuse=$(git -C $W/dev/snapy-480 rev-parse HEAD)"
trun() { pkg=$1; name=$2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $RS --out $Q/runs_reuse/$name --days 1 --dump-hours 1000 --integration '{"implicit-scheme": 9, "cfl": 1.5}' --dynamics '{"acoustic-filter": true}' > $Q/runs_reuse/$name.log 2>&1; rc=$?; echo "R480T3_TIME $name rc=$rc $(grep -E '^\{"steps"' $Q/runs_reuse/$name.log | tail -1 | cut -c1-300)"; [ $rc -ne 0 ] && tail -3 $Q/runs_reuse/$name.log | cut -c1-200; }
for rep in 1 2 3; do trun $W/aam/lane4c/479/pkg_main8a_cu main_filt15_r$rep; trun $Q/pkg_480_6da3_cu base3_filt15_r$rep; trun $Q/pkg_480_cu reuse3_filt15_r$rep; done
echo "R480T3_DONE $(date -u +%FT%TZ)"
