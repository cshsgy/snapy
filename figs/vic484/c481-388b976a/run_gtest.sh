#!/bin/bash
W=$WS
cd $W/dev/snapy-484/build-nc/tests
echo "START $(date -u) head=$(git -C $W/dev/snapy-484 rev-parse --short HEAD)"
export CUDA_VISIBLE_DEVICES=0
timeout 1200 ./test_prescribed_after_sources.release --gtest_color=no
rc=$?
echo "rc=$rc" > $W/aam/c481/gtest.rc
echo "END $(date -u) rc=$rc"
