#!/bin/bash
# #480 FINAL head 68685e3e (tree 57b84523 = fix 0a0cf53c (src == bfc44b7e) + Zoey's docs commits + merge of main 26c5f0c8): CUDA build + Xi's rerun list. Markers R480F_*.
SHA=68685e3e9edd50d3a47d7afbe39ffdf3305cc4fc; W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480; S=$W/dev/snapy
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
R=$Q/results/final; ST=$Q/states/final; L=$Q/logs/final; mkdir -p $R $ST $L
echo "R480F_START $(date -u +%FT%TZ) sha=$SHA"
git -C $S fetch -q origin pull/480/head && git -C $T checkout -q --detach $SHA || { echo R480F_CHECKOUT_FAIL; exit 3; }
echo "R480F_HEAD $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"
git -C $T diff 26c5f0c8 $SHA -- src/ > $R/diff_src_vs_main26.patch; git -C $T diff 8ae4aab0 bfc44b7e36be78be52fc97e2ba8c0b42a2cb9aa1 -- src/ > $R/diff_src_bfc44b7e.patch; cmp -s $R/diff_src_vs_main26.patch $R/diff_src_bfc44b7e.patch && echo "R480F_SRCDIFF identical sha256=$(sha256sum $R/diff_src_vs_main26.patch | cut -c1-16)" || echo "R480F_SRCDIFF DIFFERS"
git -C $T diff --stat 386c65a3 $SHA -- src > $R/diff_stat_src_vs_386c65a3.txt; git -C $T diff --stat 6da3c4f0 $SHA > $R/diff_stat_vs_6da3c4f0.txt
cd $T; ln -sfn build-cu build; nice -n 10 cmake --build $T/build-cu -j 20 > $L/build_cu.log 2>&1; rc=$?; echo "R480F_BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E ' error' $L/build_cu.log; exit 1; }
rm -rf build-cu/lib.linux-* build-cu/temp.linux-* $Q/pkg_480_cu; $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_480_cu . > $L/pkg_cu.log 2>&1; echo "R480F_PIP_EXIT=$?"
cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('R480F_IMPORT_OK', torch.cuda.is_available())"
echo "R480F_BUILD_DONE $(date -u +%FT%TZ)"
py() { local pkg=$1 tag=$2; shift 2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python "$@" > $L/$tag.log 2>&1; local rc=$?; echo "RUN $tag exit=$rc $(grep -h -E 'L4SEAM_RESULT|FOB_RESULT|FP64_RETRY|PASS|FAIL|limit' $L/$tag.log | tail -3 | tr '\n' ' | ')"; }
PH=$Q/pkg_480_cu; PM=$W/aam/lane4c/479/pkg_main26_cu; P6=$Q/pkg_480_6da3_cu
# 1. six-panel sphere, filter on: cuda-graph vs eager (FP64 and FP32 key), vs 6da3c4f0 and vs 386c65a3; filter off vs 6da3c4f0
py $PH sph64_on_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --steps 10 --out $R/sphere_final_on_keyon64.json --state-out $ST/sphere_final_on_keyon64.pt
py $PH sph64_on_eager $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --execution eager --steps 10 --out $R/sphere_final_on_keyon64_eager.json --state-out $ST/sphere_final_on_keyon64_eager.pt
py $PH sph64_off_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter off --steps 10 --out $R/sphere_final_off_keyon64.json --state-out $ST/sphere_final_off_keyon64.pt
py $PH sph32_on_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon32 --filter on --steps 10 --out $R/sphere32_final_on.json --state-out $ST/sphere32_final_on.pt
py $PH sph32_on_eager $Q/graph_count_sphere_filter.py --snapy $T --arm keyon32 --filter on --execution eager --steps 10 --out $R/sphere32_final_on_eager.json --state-out $ST/sphere32_final_on_eager.pt
$VENV/bin/python - <<PY
import torch
def cmp(a, b, tag):
    x = torch.load(a, weights_only=False); y = torch.load(b, weights_only=False); rows=[]
    for i, (p, q) in enumerate(zip(x["blocks"], y["blocks"])):
        d = {k: float((p[k].double() - q[k].double()).abs().max()) for k in ("hydro_u", "scalar_s", "hydro_u_total")}
        rel = float((p["hydro_u"].double() - q["hydro_u"].double()).abs().max() / p["hydro_u"].double().abs().max())
        rows.append(f"panel{i}: hydro_u {d['hydro_u']:.3e} (rel {rel:.2e}) scalar_s {d['scalar_s']:.3e} total {d['hydro_u_total']:.3e}")
    same = all(torch.equal(p[k], q[k]) for p, q in zip(x["blocks"], y["blocks"]) for k in ("hydro_u", "scalar_s", "hydro_u_total"))
    print(f"R480F_CMP {tag}: {'bitwise identical' if same else 'DIFFERENT'}; " + "; ".join(rows))
cmp("$ST/sphere_final_on_keyon64.pt", "$ST/sphere_final_on_keyon64_eager.pt", "FP64 final: cuda-graph vs eager, filter on (must be zero)")
cmp("$ST/sphere_final_on_keyon64.pt", "$Q/states/sphere_head_on_keyon64.pt", "FP64 final vs 6da3c4f0, cuda-graph, filter on (round-off allowed)")
cmp("$ST/sphere_final_on_keyon64.pt", "$Q/states/reuse/sphere_reuse_on_keyon64.pt", "FP64 final vs 386c65a3, cuda-graph, filter on")
cmp("$ST/sphere_final_off_keyon64.pt", "$Q/states/sphere_head_off_keyon64.pt", "FP64 final vs 6da3c4f0, filter off (bitwise expected)")
cmp("$ST/sphere32_final_on.pt", "$ST/sphere32_final_on_eager.pt", "FP32 key final: cuda-graph vs eager, filter on (must be zero)")
cmp("$ST/sphere32_final_on.pt", "$Q/states/reuse/sphere32_base_on.pt", "FP32 key final vs 6da3c4f0, cuda-graph, filter on")
PY
# 2. Cartesian: filter on vs 6da3c4f0 (n48 column, n12), filter off vs main 26c5f0c8 (fresh main26 run) and vs main 8ae4aab0's state
py $PH fob_n48_on_final $Q/filteroff_bitwise.py --snapy $T --n 48 --steps 30 --filter on --device cuda --column --out $R/fob_n48_on_final.pt
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n48_on_final.pt $Q/results/fob_n48_on_head.pt | sed 's/^/R480F_ n48 on vs 6da3c4f0: /'
py $PH fob_n12_on_final $Q/filteroff_bitwise.py --snapy $T --n 12 --steps 30 --filter on --device cuda --out $R/fob_n12_on_final.pt
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n12_on_final.pt $Q/results/fob_n12_on_head.pt | sed 's/^/R480F_ n12 on vs 6da3c4f0: /'
py $PH fob_n48_off_final $Q/filteroff_bitwise.py --snapy $T --n 48 --steps 30 --filter off --device cuda --column --out $R/fob_n48_off_final.pt
py $PM fob_n48_off_main26 $Q/filteroff_bitwise.py --snapy $T --n 48 --steps 30 --filter off --device cuda --column --out $R/fob_n48_off_main26.pt
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n48_off_final.pt $R/fob_n48_off_main26.pt | sed 's/^/R480F_ n48 off vs main26: /'
$VENV/bin/python $Q/filteroff_bitwise.py --compare $R/fob_n48_off_final.pt $Q/results/fob_n48_off_main.pt | sed 's/^/R480F_ n48 off vs main8a: /'
# 3. rest/band/quiet (cpu + cuda) and ctest incl. test_lu_failure
for c in rest band quiet; do py $PH rest_final_$c $T/tests/test_acoustic_filter_rest.py --case $c; done
for c in rest band quiet; do echo "R480F_DEVICES $c: $(grep -oE 'PASS (cpu|cuda) '$c $L/rest_final_$c.log | tr '\n' ' ')"; done
cd $T/build-cu && ctest -R 'test_acoustic_filter_increment_(rounding|trace_cloud|trace_donor)(_cuda)?\.release$|^test_acoustic_mesh_conservation\.release$|^test_acoustic_filter_increment\.release$|test_lu_failure' -V > $L/ctest_final.log 2>&1; echo "R480F_CTEST exit=$? $(grep -E 'tests passed|tests failed' $L/ctest_final.log)"
grep -E '^\s*[0-9]+/[0-9]+ Test' $L/ctest_final.log | sed 's/^/R480F_CT /' | cut -c1-120
# 4. retry deck A + B at the final head; compare vs the saved 6da3c4f0 outputs, with count changes counted
RS=$Q/retry/src/fp64_retry_deck.py; RO=$Q/retry/out; mkdir -p $RO
rr() { tag=$1; shift; cd /tmp && OMP_NUM_THREADS=2 PYTHONPATH=$PH:$HP:$KP $VENV/bin/python $RS --device cuda "$@" > $L/retry_$tag.log 2>&1; rc=$?; echo "R480F_RETRY $tag rc=$rc $(grep -E '^(retried columns in total|execution report)' $L/retry_$tag.log | tr '\n' ' ' | cut -c1-200)"; grep -E '^step' $L/retry_$tag.log | grep -vc 'redo 0' | sed 's/^/R480F_RETRY_REDO_NONZERO_LINES /'; }
rr on_final --out $RO/on_final.pt; rr split_final --split --out $RO/split_final.pt; rr off_eager_final --filter-off --cfl 0.5 --out $RO/off_eager_final.pt; rr off_graph_final --filter-off --cfl 0.5 --execution cuda-graph --strict --out $RO/off_graph_final.pt
$VENV/bin/python - <<PY
import torch
def cmp(a, b, tag):
    x = torch.load("$RO/"+a, weights_only=False); y = torch.load("$RO/"+b, weights_only=False)
    u, v = x["u"], y["u"]; nd = int(u.ne(v).sum()); mx = float((u-v).abs().max()); ce = x["counts"] == y["counts"]
    flat = lambda c: [t for row in c for t in (row if isinstance(row, list) else [row])]
    fa, fb = flat(x["counts"]), flat(y["counts"]); nc = sum(1 for p, q in zip(fa, fb) if p != q) + abs(len(fa)-len(fb))
    print(f"R480F_RCMP {tag}: values differing {nd} of {u.numel()} max|diff| {mx:.3e}; counts equal {ce}; count entries changed {nc} of {len(fa)}")
cmp("on_6da3c4f0.pt", "on_final.pt", "A plain: 6da3c4f0 vs final"); cmp("split_6da3c4f0.pt", "split_final.pt", "A split: 6da3c4f0 vs final")
cmp("on_386c65a3.pt", "on_final.pt", "A plain: 386c65a3 vs final")
cmp("off_eager_final.pt", "off_graph_final.pt", "B: eager vs strict cuda-graph at final (must be zero)")
cmp("off_eager_6da3c4f0.pt", "off_eager_final.pt", "B eager: 6da3c4f0 vs final"); cmp("off_graph_6da3c4f0.pt", "off_graph_final.pt", "B graph: 6da3c4f0 vs final")
PY
echo "R480F_DONE $(date -u +%FT%TZ)"
