#!/bin/bash
# #480 CUDA seat at 6da3c4f0 vs main 8ae4aab0: waits for both CUDA builds, then the #470 tests (head pass / main fail), #469 increment
# cases + energy test by ctest in build-cu, filter-off bitwise head vs main on CUDA. Markers: R480_START, RUN <tag> exit=, R480_DONE.
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480; TM=$W/dev/snapy-main8a
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0
PH=$Q/pkg_480_cu; PM=$W/aam/lane4c/479/pkg_main8a_cu; R=$Q/results; mkdir -p $R $Q/logs
until grep -q BUILD480_DONE $Q/logs_build_480.log 2>/dev/null && grep -q BUILD8A_DONE $W/aam/lane4c/479/logs_build_main8a.log 2>/dev/null; do sleep 30; done
echo "R480_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD) tree=$(git -C $T rev-parse HEAD^{tree}) main=$(git -C $TM rev-parse HEAD)"
grep -h "IMPORT_OK\|BUILD_CU" $Q/logs_build_480.log $W/aam/lane4c/479/logs_build_main8a.log
py() { local pkg=$1 tag=$2; shift 2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python "$@" > $Q/logs/$tag.log 2>&1; local rc=$?
  echo "RUN $tag exit=$rc $(grep -h -E 'PASS|FAIL|limit|retry|rate|FOB_RESULT|AssertionError|Error' $Q/logs/$tag.log | tail -4 | tr '\n' ' | ')"; }
# 1. the three #470 tests on the head (script runs cpu then cuda), 2. the same test file against main (expect fail)
for c in rest band quiet; do py $PH rest_head_$c $T/tests/test_acoustic_filter_rest.py --case $c; done
for c in rest band quiet; do py $PM rest_main_${c}_cpufirst $T/tests/test_acoustic_filter_rest.py --case $c; done   # stops at the CPU assertion (expected)
for c in rest band quiet; do py $PM rest_main_${c}_cudaonly $Q/rest_cuda_only.py $T $c; done                             # CUDA part on main in its own process
for c in rest band quiet; do echo "HEAD_DEVICES $c: $(grep -oE 'PASS (cpu|cuda) '$c $Q/logs/rest_head_$c.log | tr '\n' ' ')"; done
# 3. ctest: #469 increment cases cpu + cuda, energy test, on the head build; main build: rounding/trace_donor (no trace_cloud there)
cd $T/build-cu && ctest -R 'test_acoustic_filter_increment_(rounding|trace_cloud|trace_donor)(_cuda)?\.release$|^test_acoustic_mesh_conservation\.release$|^test_acoustic_filter_increment\.release$' -V > $Q/logs/ctest_head.log 2>&1; echo "CTEST_HEAD exit=$? $(grep -E 'tests passed|tests failed' $Q/logs/ctest_head.log | tail -1)"; grep -E "^[0-9]+/[0-9]+ Test" $Q/logs/ctest_head.log
cd $TM/build-cu && ctest -R 'test_acoustic_filter_increment_(rounding|trace_donor)(_cuda)?\.release$|^test_acoustic_mesh_conservation\.release$' -V > $Q/logs/ctest_main.log 2>&1; echo "CTEST_MAIN exit=$? $(grep -E 'tests passed|tests failed' $Q/logs/ctest_main.log | tail -1)"; grep -E "^[0-9]+/[0-9]+ Test" $Q/logs/ctest_main.log
# 4. filter-off bitwise head vs main on CUDA (n=12 isothermal, n=48 column), 30 steps at cfl 0.5; filter ON for information
for cfg in "12 off" "48 off --column" "12 on" "48 on --column"; do set -- $cfg; n=$1; f=$2; col=$3; tag=fob_n${n}_${f}
  py $PH ${tag}_head $Q/filteroff_bitwise.py --snapy $T --n $n --steps 30 --filter $f --device cuda $col --out $R/${tag}_head.pt
  py $PM ${tag}_main $Q/filteroff_bitwise.py --snapy $T --n $n --steps 30 --filter $f --device cuda $col --out $R/${tag}_main.pt
  $VENV/bin/python $Q/filteroff_bitwise.py --compare $R/${tag}_head.pt $R/${tag}_main.pt | tee -a $R/bitwise.txt
done
echo "R480_DONE $(date -u +%FT%TZ)"
