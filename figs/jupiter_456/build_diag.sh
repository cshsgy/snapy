#!/bin/bash
W=$WS; S=$W/dev/snapy-main456; Q=$W/aam/jupiter_456
echo "DIAG_BUILD_START $(date -u +%FT%TZ)"
export PATH=/usr/local/cuda-12.8/bin:$PATH
nice -n 10 make -C $S/build-cu -j8 snap_release snap_cuda_release > $Q/logs/build_diag_make.log 2>&1; rc=$?
echo "DIAG_BUILD_MAKE rc=$rc $(date -u +%FT%TZ)"
if [ $rc -eq 0 ]; then
  rm -rf $Q/pkg_main456_diag; cp -a $Q/pkg_main456_cu $Q/pkg_main456_diag
  cp -f $S/build-cu/lib/libsnap_release.so $S/build-cu/lib/libsnap_cuda_release.so $Q/pkg_main456_diag/snapy/lib/
  grep -c VICCLAMP $S/build-cu/lib/libsnap_cuda_release.so $S/build-cu/lib/libsnap_release.so | sed 's/^/DIAG_BUILD_STRINGS /'
  echo "DIAG_BUILD_DONE $(date -u +%FT%TZ)"
else echo "DIAG_BUILD_FAILED"; tail -30 $Q/logs/build_diag_make.log; fi
