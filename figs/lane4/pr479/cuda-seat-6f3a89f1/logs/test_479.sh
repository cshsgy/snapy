#!/bin/bash
# #479 seat: booking ctests + tracer register test with the head's package (CPU and CUDA where the tests run them). Markers T479_*.
W=$WS; L=$W/aam/lane4c; T=$W/dev/snapy-479
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$L/pkg_479:$KP:$HP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
echo "T479_START $(date -u +%FT%TZ)"
cd $T && cmake -S $T -B $T/build-cu -DSNAPY_TEST_PYTHONPATH=$L/pkg_479 > $L/logs/cfg_479_tests.log 2>&1; echo "T479_CFG rc=$? $(grep -m1 'python ctests import' $L/logs/cfg_479_tests.log)"
cd $T/build-cu && ctest -R 'tracer|booking|wall|perturbation_flux|fp32' --output-on-failure > $L/logs/ctest_479_tracer.log 2>&1; echo "T479_TRACER rc=$? $(grep -E 'tests passed|tests failed' $L/logs/ctest_479_tracer.log | tail -1)"
grep -E '\*\*\*Failed|\*\*\*Timeout' $L/logs/ctest_479_tracer.log | head -10
grep -E 'key-on FP32: hydro_u' $L/logs/ctest_479_tracer.log | head -3
echo "T479_DONE $(date -u +%FT%TZ)"
