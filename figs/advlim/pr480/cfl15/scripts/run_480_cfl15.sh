#!/bin/bash
# #480 cfl 1.5 pushed head (arg 1 = full sha): fetch, diffs vs 68685e3e + 448bf7d8, CUDA build + cap-touched tests + sphere carry-over run. Markers R480F_*.
SHA=${1:?full sha}; W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
R=$Q/results/cfl15; ST=$Q/states/cfl15; L=$Q/logs/cfl15; mkdir -p $R $ST $L
echo "R480F_START $(date -u +%FT%TZ) sha=$SHA"
git -C $T fetch -q origin pull/480/head || { echo R480F_FETCH_FAIL; exit 3; }
[ "$(git -C $T rev-parse FETCH_HEAD)" = "$SHA" ] || { echo "R480F_HEAD_MISMATCH fetched=$(git -C $T rev-parse FETCH_HEAD)"; exit 3; }
git -C $T checkout -q --detach $SHA || { echo R480F_CHECKOUT_FAIL; exit 3; }
echo "R480F_COAUTHOR_LINES $(git -C $T log --format=%B 26c5f0c8..$SHA | grep -ci co-authored)"
git -C $T diff --stat 448bf7d8 $SHA -- src tests cmake CMakeLists.txt examples .github python > $R/diff_stat_vs_448bf7d8.txt; echo "R480F_DIFF_VS_448bf7d8:"; cat $R/diff_stat_vs_448bf7d8.txt
git -C $T diff 448bf7d8 $SHA -- src tests > $R/diff_src_tests_vs_448bf7d8.patch
git -C $T diff --stat 68685e3e $SHA -- src > $R/diff_src_stat_vs_68685e3e.txt; echo "R480F_SRC_VS_68685e3e:"; cat $R/diff_src_stat_vs_68685e3e.txt
echo "R480F_ASPECT_CHECK_IN_SRC $(git -C $T grep -ci aspect $SHA -- src/hydro/acoustic_filter.cpp)"
echo "R480F_HEAD $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"
git -C $T diff 68685e3e $SHA -- src/ > $R/diff_src_vs_68685e3e.patch; echo "R480F_SRCDIFF lines=$(wc -l < $R/diff_src_vs_68685e3e.patch) sha256=$(sha256sum $R/diff_src_vs_68685e3e.patch | cut -c1-16)"; git -C $T diff --stat 68685e3e $SHA > $R/diff_stat_vs_68685e3e.txt
cd $T; ln -sfn build-cu build; nice -n 10 cmake --build $T/build-cu -j 20 > $L/build_cu.log 2>&1; rc=$?; echo "R480F_BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E ' error' $L/build_cu.log; exit 1; }
rm -rf build-cu/lib.linux-* build-cu/temp.linux-* $Q/pkg_480_cfl15_cu; $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_480_cfl15_cu . > $L/pkg_cu.log 2>&1; echo "R480F_PIP_EXIT=$?"
cd /tmp && PYTHONPATH=$Q/pkg_480_cfl15_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('R480F_IMPORT_OK', torch.cuda.is_available())"
echo "R480F_BUILD_DONE $(date -u +%FT%TZ)"
PH=$Q/pkg_480_cfl15_cu
py() { local pkg=$1 tag=$2; shift 2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python "$@" > $L/$tag.log 2>&1; local rc=$?; echo "RUN $tag exit=$rc $(grep -h -E 'PASS|FAIL|limit' $L/$tag.log | tail -2 | tr '\n' ' | ')"; }
# 1. carry-over: six-panel sphere filter on, cfl 1.5 (script default), FP64 key, cuda-graph and eager; must be bitwise = states/final
py $PH sph64_on_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --steps 10 --out $R/sphere_cfl15_on_keyon64.json --state-out $ST/sphere_cfl15_on_keyon64.pt
py $PH sph64_on_eager $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --execution eager --steps 10 --out $R/sphere_cfl15_on_keyon64_eager.json --state-out $ST/sphere_cfl15_on_keyon64_eager.pt
$VENV/bin/python - <<PY
import torch
def cmp(a, b, tag):
    x = torch.load(a, weights_only=False); y = torch.load(b, weights_only=False)
    same = all(torch.equal(p[k], q[k]) for p, q in zip(x["blocks"], y["blocks"]) for k in ("hydro_u", "scalar_s", "hydro_u_total"))
    mx = max(float((p[k].double() - q[k].double()).abs().max()) for p, q in zip(x["blocks"], y["blocks"]) for k in ("hydro_u", "scalar_s", "hydro_u_total"))
    print(f"R480F_CMP {tag}: {'bitwise identical' if same else 'DIFFERENT'} max|diff| {mx:.3e}")
cmp("$ST/sphere_cfl15_on_keyon64.pt", "$Q/states/final/sphere_final_on_keyon64.pt", "cuda-graph filter on: $SHA vs 68685e3e (must be zero)")
cmp("$ST/sphere_cfl15_on_keyon64_eager.pt", "$Q/states/final/sphere_final_on_keyon64_eager.pt", "eager filter on: $SHA vs 68685e3e (must be zero)")
cmp("$ST/sphere_cfl15_on_keyon64.pt", "$ST/sphere_cfl15_on_keyon64_eager.pt", "$SHA: cuda-graph vs eager (must be zero)")
PY
# 2. the tests the cap touches + new tests (cpu and cuda arms inside each python test; ctest registrations at $SHA)
export PYTHONPATH=$PH:$HP:$KP OMP_NUM_THREADS=4
cd $T/build-cu && ctest -R 'test_acoustic_mesh|test_lu_failure|test_acoustic_coupling|test_pert_tracer_walls|test_acoustic_sphere_|test_acoustic_filter_rest_|test_acoustic_filter_increment' -V --timeout 1800 > $L/ctest_cfl15.log 2>&1; echo "R480F_CTEST exit=$? $(grep -E 'tests passed|tests failed' $L/ctest_cfl15.log)"
grep -E '^\s*[0-9]+/[0-9]+ Test' $L/ctest_cfl15.log | sed 's/^/R480F_CT /' | cut -c1-120
grep -E 'The following tests FAILED' -A 20 $L/ctest_cfl15.log | sed 's/^/R480F_FAILED /'
grep -E 'PASS (cpu|cuda)|SKIP|FAIL' $L/ctest_cfl15.log | sed 's/^/R480F_PY /' | cut -c1-120 | head -80
echo "R480F_DONE $(date -u +%FT%TZ)"
