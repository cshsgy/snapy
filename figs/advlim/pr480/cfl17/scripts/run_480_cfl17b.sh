#!/bin/bash
# #480 cfl 1.7 commit 448bf7d8: (b) cap-touched python ctests with the package on PYTHONPATH, then the full C++ + Python suites in build-cu (-j4, then failed ones serially). Markers R480CB_*.
SHA=448bf7d8be2df901b8f21256035f50020b941154; W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PH=$Q/pkg_480_cfl17_cu
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$PH:$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
L=$Q/logs/cfl17; mkdir -p $L
echo "R480CB_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
[ "$(git -C $T rev-parse HEAD)" = "$SHA" ] || { echo R480CB_WRONG_HEAD; exit 3; }
cd $T/build-cu && ctest -R 'test_acoustic_coupling|test_pert_tracer_walls|test_acoustic_sphere_|test_acoustic_filter_rest_' -V --timeout 1800 > $L/ctest_cfl17_py.log 2>&1; echo "R480CB_CTEST_PY exit=$? $(grep -E 'tests passed|tests failed' $L/ctest_cfl17_py.log)"
grep -E '^\s*[0-9]+/[0-9]+ Test' $L/ctest_cfl17_py.log | sed 's/^/R480CB_CT /' | cut -c1-120
grep -E 'PASS (cpu|cuda)|SKIP' $L/ctest_cfl17_py.log | sed 's/^/R480CB_PY /' | cut -c1-120 | head -60
echo "R480CB_PY_DONE $(date -u +%FT%TZ)"
# full suites: everything registered (C++ and python), -j4 first
cd $T/build-cu && ctest -j 4 --timeout 1800 > $L/ctest_full_j4.log 2>&1; echo "R480CB_FULL_J4 exit=$? $(grep -E 'tests passed|tests failed' $L/ctest_full_j4.log)"
echo "R480CB_FULL_J4 passed=$(grep -cE 'Test +#[0-9]+: .*Passed' $L/ctest_full_j4.log) skipped=$(grep -cE 'Test +#[0-9]+: .*Skipped' $L/ctest_full_j4.log) disabled=$(grep -cE 'Test +#[0-9]+: .*Disabled' $L/ctest_full_j4.log) failed=$(grep -cE 'Test +#[0-9]+: .*(Failed|Timeout|Not Run)' $L/ctest_full_j4.log)"
grep -E 'Test +#[0-9]+: .*(Failed|Timeout|Not Run)' $L/ctest_full_j4.log | sed 's/^/R480CB_J4_FAIL /' | cut -c1-140
# serial rerun of failures
cd $T/build-cu && ctest --rerun-failed --output-on-failure --timeout 1800 > $L/ctest_full_rerun.log 2>&1; echo "R480CB_RERUN exit=$? $(grep -E 'tests passed|tests failed|No tests were found' $L/ctest_full_rerun.log)"
grep -E 'Test +#[0-9]+: .*(Passed|Failed|Timeout|Skipped|Not Run)' $L/ctest_full_rerun.log | sed 's/^/R480CB_RERUN_CT /' | cut -c1-140
echo "R480CB_DONE $(date -u +%FT%TZ)"
