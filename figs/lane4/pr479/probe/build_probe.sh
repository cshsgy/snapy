#!/bin/bash
# Build + run Xinyue's probe_gpu.cpp (sha256 c68dfa2f) against a snapy CUDA build tree using the compile/link line of
# test_prescribed_after_sources.release. Usage: build_probe.sh <build-cu dir> <tag> [extra -D flags, e.g. -DCAND_C]
B=$1; tag=$2; shift 2; EXTRA="$*"
W=$WS; Q=$W/aam/lane4c/479/probe; O=$Q/out_$tag; mkdir -p $O
D=$B/tests/CMakeFiles/test_prescribed_after_sources.release.dir
DEFS=$(grep '^CXX_DEFINES' $D/flags.make | cut -d= -f2-); INCS=$(grep '^CXX_INCLUDES' $D/flags.make | cut -d= -f2-); FLG=$(grep '^CXX_FLAGS' $D/flags.make | cut -d= -f2-)
echo "PROBE_BUILD_START $tag $(date -u +%FT%TZ) tree=$(git -C $B/.. rev-parse HEAD) extra='$EXTRA'"
/usr/bin/c++ $DEFS $INCS $FLG $EXTRA -o $O/probe_gpu.o -c $Q/probe_gpu.cpp > $O/compile.log 2>&1; rc=$?; echo "PROBE_COMPILE_EXIT=$rc"; [ $rc -ne 0 ] && { head -20 $O/compile.log; exit 1; }
LINK=$(cat $D/link.txt | sed -e "s#CMakeFiles/test_prescribed_after_sources.release.dir/test_prescribed_after_sources.cpp.o#$O/probe_gpu.o#" -e "s#-o test_prescribed_after_sources.release#-o $O/probe_gpu#")
(cd $B/tests && eval "$LINK") > $O/link.log 2>&1; rc=$?; echo "PROBE_LINK_EXIT=$rc"; [ $rc -ne 0 ] && { head -20 $O/link.log; exit 1; }
KP=$W/aam/r469/pkg_kintera_cu278/kintera/lib; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; TL=$W/.venv/lib/python3.12/site-packages/torch/lib
cd $B/tests && LD_LIBRARY_PATH=$KP:$NCL:$TL:$B/lib CUDA_VISIBLE_DEVICES=0 $O/probe_gpu > $O/run.log 2>&1; rc=$?; echo "PROBE_RUN_EXIT=$rc"
grep -E "^DEV|hydro|tracer|booked|total|PASSED|FAILED|OK \]|rel" $O/run.log | head -40
echo "PROBE_BUILD_DONE $tag $(date -u +%FT%TZ)"
