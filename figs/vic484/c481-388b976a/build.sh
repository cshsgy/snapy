#!/bin/bash
cd $WS/dev/snapy-484
echo "START $(date -u)"
nice -n 10 cmake --build build-nc --target test_prescribed_after_sources.release -j 16
rc=$?
echo "rc=$rc" > $WS/aam/c481/build.rc
echo "END $(date -u) rc=$rc"
