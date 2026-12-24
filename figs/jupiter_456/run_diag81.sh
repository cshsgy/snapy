#!/bin/bash
# Cycle-81 (native_f15) and cycle-26 (substep) clamp diagnosis with the instrumented local build (pkg_main456_diag).
# Waits for chain 2 (J456B_RUN_DONE) and the diag build (DIAG_BUILD_DONE). Markers DIAG81_*.
W=$WS; Q=$W/aam/jupiter_456; PK=$Q/pkg_main456_diag
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PK:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 DEVICE=cuda DEVICE_ID=0
LOAD=$W/aam/soundwave/x5trial/state_ctl_day6.pt; D=$Q/runs_diag81; mkdir -p $D
echo "DIAG81_START $(date -u +%FT%TZ)"
until grep -q '^J456B_RUN_DONE' $Q/logs_run_456b.log 2>/dev/null; do sleep 20; done
until grep -q '^DIAG_BUILD_DONE\|^DIAG_BUILD_FAILED' $Q/logs/build_diag.log 2>/dev/null; do sleep 20; done
grep -q '^DIAG_BUILD_DONE' $Q/logs/build_diag.log || { echo "DIAG81_ABORT build failed"; exit 1; }
run() { # name, extra args...
  local name=$1; shift; mkdir -p $D/$name; cd /tmp
  $PY $Q/jv456.py "$@" --out $D/$name > $D/$name/run.log 2>&1 < /dev/null; local rc=$?
  echo "DIAG81_RUN $name rc=$rc redo=$(grep -c '^REDO' $D/$name/run.log) clamp_lines=$(grep -c '^VICCLAMP' $D/$name/run.log) $(grep -E '^SUMMARY' $D/$name/run.log | cut -c1-120)"
}
# A. native_f15: run to cycle 78 (deterministic), save state
run f15_to78 --deck $Q/decks/native_f15_adv1.yaml --load $LOAD --arm native --max-steps 78 --save-state $D/state_f15_c78.pt
T78=$(python3 -c "import csv;r=list(csv.reader(open('$D/f15_to78/steps.csv')));print(r[-1][1])")
# B. from cycle 78: 5 steps as is (reactions on), dumping stage inputs around cycle 81, argmax diagnostics
run f15_c78_on  --deck $Q/decks/native_f15_adv1.yaml --load $D/state_f15_c78.pt --arm native --max-steps 5 --start-cycle 78 --start-t $T78 --diag-argmax on --dump-stages 81,82 --dump-dir $D/f15_c78_on/dumps
# C. same state, reactions off
run f15_c78_off --deck $Q/decks/native_f15_adv1.yaml --load $D/state_f15_c78.pt --arm native --max-steps 5 --start-cycle 78 --start-t $T78 --chemistry off --diag-argmax on --dump-stages 81,82 --dump-dir $D/f15_c78_off/dumps
# D. substep: run to cycle 23 with clamp on, save
run sub_to23 --deck $Q/decks/sedoff_f15_adv1.yaml --load $LOAD --arm substep --clamp-negative on --max-steps 23 --save-state $D/state_sub_c23.pt
T23=$(python3 -c "import csv;r=list(csv.reader(open('$D/sub_to23/steps.csv')));print(r[-1][1])")
# E. from cycle 23: 5 steps as is (operator + reactions), F. reactions off, G. no operator from the same state (noop, reactions on)
run sub_c23_on  --deck $Q/decks/sedoff_f15_adv1.yaml --load $D/state_sub_c23.pt --arm substep --clamp-negative on --max-steps 5 --start-cycle 23 --start-t $T23 --diag-argmax on --dump-stages 26,27 --dump-op-cycles 24,25,26 --dump-dir $D/sub_c23_on/dumps
run sub_c23_skip26 --deck $Q/decks/sedoff_f15_adv1.yaml --load $D/state_sub_c23.pt --arm substep --clamp-negative on --max-steps 5 --start-cycle 23 --start-t $T23 --diag-argmax on --skip-op-cycles 26 --dump-stages 26,27 --dump-dir $D/sub_c23_skip26/dumps
run sub_c23_skip25 --deck $Q/decks/sedoff_f15_adv1.yaml --load $D/state_sub_c23.pt --arm substep --clamp-negative on --max-steps 5 --start-cycle 23 --start-t $T23 --diag-argmax on --skip-op-cycles 25 --dump-stages 26,27 --dump-dir $D/sub_c23_skip25/dumps
run sub_c23_off --deck $Q/decks/sedoff_f15_adv1.yaml --load $D/state_sub_c23.pt --arm substep --clamp-negative on --max-steps 5 --start-cycle 23 --start-t $T23 --chemistry off --diag-argmax on --dump-stages 26,27 --dump-op-cycles 24,25,26 --dump-dir $D/sub_c23_off/dumps
run sub_c23_noop --deck $Q/decks/sedoff_f15_adv1.yaml --load $D/state_sub_c23.pt --arm noop --max-steps 5 --start-cycle 23 --start-t $T23 --diag-argmax on
# H. per-layer profiles at the semi-Lagrangian abort time (t = 69829.04171683078 s = 0.80820 day) for the four other arms
for arm in native_ctl045 native_f15 noop substep; do case $arm in native_ctl045) deck=$Q/decks/native_ctl045.yaml; mode=native; ex="";; native_f15) deck=$Q/decks/native_f15_adv1.yaml; mode=native; ex="";; noop) deck=$Q/decks/sedoff_f15_adv1.yaml; mode=noop; ex="";; substep) deck=$Q/decks/sedoff_f15_adv1.yaml; mode=substep; ex="--clamp-negative on";; esac
  run t69829_$arm --deck $deck --load $LOAD --arm $mode $ex --days 0.80820418
done
echo "DIAG81_DONE $(date -u +%FT%TZ)"
