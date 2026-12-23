#!/bin/bash
# After run_480_reuse.sh: the FP32-solve arm (keyon32) on the six-panel sphere with the filter on, cuda-graph vs eager, at the reuse head
# and at 6da3c4f0, with the FP64 retry column count (fp64_fallbacks) — Xi 1798050339. Marker R480R2_DONE.
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0
R=$Q/results/reuse; ST=$Q/states/reuse; mkdir -p $R $ST $Q/logs/reuse
until grep -q R480R_DONE $Q/logs_run480_reuse.log 2>/dev/null; do sleep 30; done
echo "R480R2_START $(date -u +%FT%TZ)"
py() { local pkg=$1 tag=$2; shift 2; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $VENV/bin/python "$@" > $Q/logs/reuse/$tag.log 2>&1; local rc=$?; echo "RUN $tag exit=$rc $(grep -h -E 'L4SEAM_RESULT|FP64_RETRY' $Q/logs/reuse/$tag.log | tr '\n' ' | ')"; }
for pk in "pkg_480_cu reuse" "pkg_480_6da3_cu base"; do set -- $pk; P=$Q/$1; tag=$2
  py $P sphere32_${tag}_on_graph $Q/graph_count_sphere_filter.py --snapy $T --arm keyon32 --filter on --steps 10 --out $R/sphere32_${tag}_on.json --state-out $ST/sphere32_${tag}_on.pt
  py $P sphere32_${tag}_on_eager $Q/graph_count_sphere_filter.py --snapy $T --arm keyon32 --filter on --execution eager --steps 10 --out $R/sphere32_${tag}_on_eager.json --state-out $ST/sphere32_${tag}_on_eager.pt
done
$VENV/bin/python - <<PY
import torch
def cmp(a, b, tag):
    x = torch.load(a, weights_only=False); y = torch.load(b, weights_only=False); rows=[]
    for i, (p, q) in enumerate(zip(x["blocks"], y["blocks"])):
        d = {k: float((p[k].double() - q[k].double()).abs().max()) for k in ("hydro_u", "scalar_s", "hydro_u_total")}
        rows.append(f"panel{i}: hydro_u {d['hydro_u']:.3e} scalar_s {d['scalar_s']:.3e} total {d['hydro_u_total']:.3e}")
    same = all(torch.equal(p[k], q[k]) for p, q in zip(x["blocks"], y["blocks"]) for k in ("hydro_u", "scalar_s", "hydro_u_total"))
    print(f"R480R2_CMP {tag}: {'bitwise identical' if same else 'DIFFERENT'}; " + "; ".join(rows))
cmp("$ST/sphere32_reuse_on.pt", "$ST/sphere32_reuse_on_eager.pt", "keyon32 reuse: cuda-graph vs eager, filter on")
cmp("$ST/sphere32_base_on.pt", "$ST/sphere32_base_on_eager.pt", "keyon32 6da3c4f0: cuda-graph vs eager, filter on")
cmp("$ST/sphere32_reuse_on.pt", "$ST/sphere32_base_on.pt", "keyon32 reuse vs 6da3c4f0, cuda-graph, filter on")
PY
echo "R480R2_DONE $(date -u +%FT%TZ)"
