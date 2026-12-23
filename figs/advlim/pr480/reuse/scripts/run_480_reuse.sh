#!/bin/bash
# #480 reuse head: build CUDA at <sha>, then the GPU checks Xi asked for. Usage: run_480_reuse.sh <sha>. Markers R480R_*.
SHA=$1; W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480; S=$W/dev/snapy; TM=$W/dev/snapy-main8a
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0
R=$Q/results/reuse; ST=$Q/states/reuse; mkdir -p $R $ST $Q/logs/reuse
echo "R480R_START $(date -u +%FT%TZ) sha=$SHA"
git -C $S fetch -q origin pull/480/head && git -C $T checkout -q --detach $SHA || { echo R480R_CHECKOUT_FAIL; exit 3; }
echo "R480R_HEAD $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"; git -C $T diff --stat 6da3c4f0 $SHA | tee $R/diff_stat_vs_6da3c4f0.txt; git -C $T diff 6da3c4f0 $SHA > $R/diff_vs_6da3c4f0.patch
cd $T; ln -sfn build-cu build; nice -n 10 cmake --build $T/build-cu -j 20 > $Q/logs/reuse/build_cu.log 2>&1; rc=$?; echo "R480R_BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E ' error' $Q/logs/reuse/build_cu.log; exit 1; }
rm -rf build-cu/lib.linux-* build-cu/temp.linux-* $Q/pkg_480_cu; $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_480_cu . > $Q/logs/reuse/pkg_cu.log 2>&1; echo "R480R_PIP_EXIT=$?"
cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('R480R_IMPORT_OK', torch.cuda.is_available())"
echo "R480R_BUILD_DONE $(date -u +%FT%TZ)"
py() { local pkg=$1 tag=$2; shift 2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python "$@" > $Q/logs/reuse/$tag.log 2>&1; local rc=$?; echo "RUN $tag exit=$rc $(grep -h -E 'L4SEAM_RESULT|FOB_RESULT|PASS|FAIL|limit|retry|FILTERGRAPH' $Q/logs/reuse/$tag.log | tail -3 | tr '\n' ' | ')"; }
PH=$Q/pkg_480_cu; PM=$W/aam/lane4c/479/pkg_main8a_cu; P6=$Q/pkg_480_6da3_cu
# 1. six-panel sphere, filter on: cuda-graph (bar 18/180/18) and eager; compare; vs 6da3c4f0 state
py $PH sphere_reuse_on_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --steps 10 --out $R/sphere_reuse_on_keyon64.json --state-out $ST/sphere_reuse_on_keyon64.pt
py $PH sphere_reuse_on_eager $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --execution eager --steps 10 --out $R/sphere_reuse_on_keyon64_eager.json --state-out $ST/sphere_reuse_on_keyon64_eager.pt
py $PH sphere_reuse_off_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter off --steps 10 --out $R/sphere_reuse_off_keyon64.json --state-out $ST/sphere_reuse_off_keyon64.pt
$VENV/bin/python - <<PY
import torch
def cmp(a, b, tag):
    x = torch.load(a, weights_only=False); y = torch.load(b, weights_only=False); rows=[]
    for i, (p, q) in enumerate(zip(x["blocks"], y["blocks"])):
        d = {k: float((p[k].double() - q[k].double()).abs().max()) for k in ("hydro_u", "scalar_s", "hydro_u_total")}
        rel = float((p["hydro_u"].double() - q["hydro_u"].double()).abs().max() / p["hydro_u"].double().abs().max())
        rows.append(f"panel{i}: hydro_u {d['hydro_u']:.3e} (rel {rel:.2e}) scalar_s {d['scalar_s']:.3e} total {d['hydro_u_total']:.3e}")
    same = all(torch.equal(p[k], q[k]) for p, q in zip(x["blocks"], y["blocks"]) for k in ("hydro_u", "scalar_s", "hydro_u_total"))
    print(f"R480R_CMP {tag}: {'bitwise identical' if same else 'DIFFERENT'}; " + "; ".join(rows))
cmp("$ST/sphere_reuse_on_keyon64.pt", "$ST/sphere_reuse_on_keyon64_eager.pt", "reuse: cuda-graph vs eager, filter on")
cmp("$ST/sphere_reuse_on_keyon64.pt", "$Q/states/sphere_head_on_keyon64.pt", "reuse vs 6da3c4f0, cuda-graph, filter on (round-off allowed)")
cmp("$ST/sphere_reuse_off_keyon64.pt", "$Q/states/sphere_head_off_keyon64.pt", "reuse vs 6da3c4f0, filter off (bitwise expected)")
PY
# 2. Cartesian: filter on vs 6da3c4f0 (bitwise expected), filter off vs main8a (bitwise)
py $PH fob_n48_on_reuse $Q/filteroff_bitwise.py --snapy $T --n 48 --steps 30 --filter on --device cuda --column --out $R/fob_n48_on_reuse.pt
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n48_on_reuse.pt $Q/results/fob_n48_on_head.pt | sed 's/^/R480R_/'
py $PH fob_n12_on_reuse $Q/filteroff_bitwise.py --snapy $T --n 12 --steps 30 --filter on --device cuda --out $R/fob_n12_on_reuse.pt
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n12_on_reuse.pt $Q/results/fob_n12_on_head.pt | sed 's/^/R480R_/'
py $PH fob_n48_off_reuse $Q/filteroff_bitwise.py --snapy $T --n 48 --steps 30 --filter off --device cuda --column --out $R/fob_n48_off_reuse.pt
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n48_off_reuse.pt $Q/results/fob_n48_off_main.pt | sed 's/^/R480R_/'
# 3. the three #470 tests on the reuse head (cpu + cuda in one process) and ctest (increment cases, energy, new lu_failure test)
for c in rest band quiet; do py $PH rest_reuse_$c $T/tests/test_acoustic_filter_rest.py --case $c; done
for c in rest band quiet; do echo "R480R_DEVICES $c: $(grep -oE 'PASS (cpu|cuda) '$c $Q/logs/reuse/rest_reuse_$c.log | tr '\n' ' ')"; done
cd $T/build-cu && ctest -R 'test_acoustic_filter_increment_(rounding|trace_cloud|trace_donor)(_cuda)?\.release$|^test_acoustic_mesh_conservation\.release$|^test_acoustic_filter_increment\.release$|test_lu_failure' -V > $Q/logs/reuse/ctest_reuse.log 2>&1; echo "R480R_CTEST exit=$? $(grep -E 'tests passed|tests failed' $Q/logs/reuse/ctest_reuse.log | tail -1)"; grep -E "^[0-9]+/[0-9]+ Test" $Q/logs/reuse/ctest_reuse.log
echo "R480R_CHECKS_DONE $(date -u +%FT%TZ)"
# 4. timing on the f3d72299 deck: 6da3c4f0 vs reuse, filter cfl 1.5, 1 model day, 3 alternating repeats (run_chain.sh pattern)
source $W/aam/jw06earth/env.sh; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4; RS=$W/aam/jw06earth/run_s9/state_d09.pt; D=$W/aam/jw06trial/run_jw06_trial.py; mkdir -p $Q/runs_reuse
trun() { pkg=$1; name=$2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python $D --restart $RS --out $Q/runs_reuse/$name --days 1 --dump-hours 1000 --integration '{"implicit-scheme": 9, "cfl": 1.5}' --dynamics '{"acoustic-filter": true}' > $Q/runs_reuse/$name.log 2>&1; rc=$?; echo "R480R_TIME $name rc=$rc $(grep -E '^\{"steps"' $Q/runs_reuse/$name.log | tail -1 | cut -c1-300)"; }
for rep in 1 2 3; do trun $P6 base_filt15_r$rep; trun $PH reuse_filt15_r$rep; done
echo "R480R_DONE $(date -u +%FT%TZ)"
