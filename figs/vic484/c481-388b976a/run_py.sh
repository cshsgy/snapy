#!/bin/bash
W=$WS; Q=$W/aam/c481; T=$W/dev/snapy-484
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$KP:$HP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
mkdir -p $Q/logs
echo "C481_START $(date -u +%FT%TZ) $(cd $T && git rev-parse --short HEAD)"
ln -sfn build-nc $T/build
L=$(ls $NCL/libnetcdf*.so* | head -1); [ -e $T/build-nc/lib/libnetcdf.so ] || ln -sfn $L $T/build-nc/lib/libnetcdf.so
python3 -c "import shutil; shutil.rmtree('$Q/pkg_c481', ignore_errors=True)"
cd $T && nice -n 10 $VENV/bin/pip install --no-deps --no-build-isolation --target $Q/pkg_c481 . > $Q/logs/pip.log 2>&1; echo "C481_PIP rc=$? $(date -u +%FT%TZ)"
cd $T/tests && PYTHONPATH=$Q/pkg_c481:$KP:$HP timeout 900 python test_perturbation_no_cast.py > $Q/logs/nocast.log 2>&1; echo "C481_NOCAST rc=$? $(grep -E 'no cross-dtype|AssertionError|cross-dtype ops' $Q/logs/nocast.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
for dev in cpu cuda; do cd $T/tests && PYTHONPATH=$Q/pkg_c481:$KP:$HP timeout 1200 python test_tracer_shortfall.py --device $dev --all-float64 > $Q/logs/shortfall_$dev.log 2>&1; echo "C481_SHORTFALL_$dev rc=$? $(grep -E '^(PASS|[0-9]+ failure)' $Q/logs/shortfall_$dev.log | tr '\n' ' ')"; done
# before-fix baseline: tests at the test commit, src at main (= 0071d841)
cd $T && git checkout -q a8df7bf6 && echo "C481_BEFORE_CHECKOUT $(git rev-parse --short HEAD) srcdiff_vs_main='$(git diff --stat 0071d841 -- src | tail -1)'"
nice -n 10 cmake --build $T/build-nc --target test_prescribed_after_sources.release -j 16 > $Q/logs/build_before.log 2>&1; echo "C481_BEFORE_BUILD rc=$?"
cd $T/build-nc/tests && timeout 1200 ./test_prescribed_after_sources.release --gtest_color=no > $Q/logs/gtest_before.log 2>&1; echo "C481_BEFORE_GTEST rc=$? $(grep -E '^\[  (PASSED|FAILED)' $Q/logs/gtest_before.log | tr '\n' ' ')"
grep -E '^\[  FAILED  \] FluxRegister\.' $Q/logs/gtest_before.log | sort -u | sed 's/^/C481_BEFORE_FAIL /'
cd $T && git checkout -q sihe/c481-cuda && nice -n 10 cmake --build $T/build-nc --target test_prescribed_after_sources.release -j 16 > $Q/logs/build_after.log 2>&1; echo "C481_AFTER_REBUILD rc=$? $(git rev-parse --short HEAD)"
cd $T/build-nc/tests && timeout 1200 ./test_prescribed_after_sources.release --gtest_color=no > $Q/logs/gtest_after2.log 2>&1; echo "C481_AFTER_GTEST2 rc=$? $(grep -E '^\[  (PASSED|FAILED)' $Q/logs/gtest_after2.log | tr '\n' ' ')"
echo "C481_DONE $(date -u +%FT%TZ)"
