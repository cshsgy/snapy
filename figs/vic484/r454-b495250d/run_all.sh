#!/bin/bash
W=$WS; T=$W/dev/snapy-484; Q=$W/aam/r454/b495
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$KP:$HP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
mkdir -p $Q/logs
n=0; until [ -f $Q/build.rc ] || [ $n -ge 360 ]; do sleep 10; n=$((n+1)); done
echo "R454_ALL_START $(date -u +%FT%TZ) $(cd $T && git rev-parse HEAD) build.rc=$(cat $Q/build.rc 2>/dev/null)"
grep -q 'rc=0' $Q/build.rc || { echo "R454_ALL_ABORT build failed"; exit 1; }
ln -sfn build-nc $T/build
python3 -c "import shutil; shutil.rmtree('$Q/pkg_r454', ignore_errors=True)"
cd $T && nice -n 10 $VENV/bin/pip install --no-deps --no-build-isolation --target $Q/pkg_r454 . > $Q/logs/pip.log 2>&1; echo "R454_PIP rc=$? $(date -u +%FT%TZ)"
cd $T/build-nc/tests && timeout 1200 ./test_prescribed_after_sources.release --gtest_color=no > $Q/logs/gtest_prescribed.log 2>&1; echo "R454_GTEST_PRESCRIBED rc=$? $(grep -E '^\[  (PASSED|FAILED)|SKIPPED' $Q/logs/gtest_prescribed.log | tr '\n' ' ')"; grep -E 'tracer_amounts_match_eager_on_cuda|keyed_stages_are_captured_once_on_cuda' $Q/logs/gtest_prescribed.log | grep -E 'OK|FAILED|SKIPPED' | sed 's/^/R454_GTEST_LINE /'
cd $T/tests && PYTHONPATH=$Q/pkg_r454:$KP:$HP timeout 900 python test_vic_counterflow.py --cuda > $Q/logs/counterflow_cuda.log 2>&1; echo "R454_COUNTERFLOW_CUDA rc=$? $(grep -E 'max temperature error|Error|assert' $Q/logs/counterflow_cuda.log | tr '\n' ';' | cut -c1-400)"
cd $T/tests && PYTHONPATH=$Q/pkg_r454:$KP:$HP timeout 900 python test_vic_counterflow.py > $Q/logs/counterflow_cpu.log 2>&1; echo "R454_COUNTERFLOW_CPU rc=$? $(grep -E 'max temperature error|^Ran|^OK|FAILED|Error' $Q/logs/counterflow_cpu.log | tr '\n' ';' | cut -c1-400)"
cd $T/tests && PYTHONPATH=$Q/pkg_r454:$KP:$HP timeout 1200 python test_tracer_shortfall.py --device cuda --all-float64 > $Q/logs/shortfall_cuda.log 2>&1; echo "R454_SHORTFALL_cuda rc=$? $(grep -E '^(PASS|[0-9]+ failure)' $Q/logs/shortfall_cuda.log | tr '\n' ' ')"
cd $T/tests && PYTHONPATH=$Q/pkg_r454:$KP:$HP timeout 900 python test_perturbation_no_cast.py > $Q/logs/nocast.log 2>&1; echo "R454_NOCAST rc=$? $(grep -E 'no cross-dtype|AssertionError|cross-dtype ops' $Q/logs/nocast.log | tail -1 | cut -c1-200)"
cd /tmp && timeout 3600 python $Q/keyoff_cuda.py > $Q/logs/keyoff_driver.log 2>&1; echo "R454_KEYOFF rc=$?"; grep -E '^(RUN|COMPARE|DRIVER)' $Q/logs/keyoff_driver.log | sed 's/^/R454_KEYOFF_LINE /'
cd $T/build-nc && cmake -S $T -B $T/build-nc -DSNAPY_TEST_PYTHONPATH=$Q/pkg_r454 > $Q/logs/cmake_testpath.log 2>&1; PYTHONPATH=$Q/pkg_r454:$KP:$HP timeout 3000 ctest -R 'vic_counterflow|prescribed_after_sources|tracer_shortfall|vic_clamp|donor_cap|vic_sphere|eb_moist|perturbation_moist|rk_stage|redo|retry' --output-on-failure > $Q/logs/ctest.log 2>&1; echo "R454_CTEST rc=$? $(grep -E 'tests passed|tests failed' $Q/logs/ctest.log | tail -1)"; grep -E 'Test +#' $Q/logs/ctest.log | grep -v Passed | sed 's/.*Test *#[0-9]*: //;s/ *\.\.\.*/ /' | sed 's/^/R454_NOTPASS /'
echo "R454_ALL_DONE $(date -u +%FT%TZ)"
