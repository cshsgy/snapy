#!/bin/bash
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=0
echo "SPHEREEAGER_START $(date -u +%FT%TZ)"
cd /tmp && PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --execution eager --steps 10 --out $Q/results/sphere_head_on_keyon64_eager.json --state-out $Q/states/sphere_head_on_keyon64_eager.pt > $Q/logs/sphere_head_on_keyon64_eager.log 2>&1; echo "RUN sphere_head_on_eager exit=$? $(grep L4SEAM_RESULT $Q/logs/sphere_head_on_keyon64_eager.log)"
cd /tmp && PYTHONPATH=$W/aam/lane4c/479/pkg_main8a_cu:$HP:$KP $VENV/bin/python $Q/graph_count_sphere_filter.py --snapy $T --arm keyon64 --filter on --execution eager --steps 10 --out $Q/results/sphere_main_on_keyon64_eager.json --state-out $Q/states/sphere_main_on_keyon64_eager.pt > $Q/logs/sphere_main_on_keyon64_eager.log 2>&1; echo "RUN sphere_main_on_eager exit=$? $(grep L4SEAM_RESULT $Q/logs/sphere_main_on_keyon64_eager.log)"
$VENV/bin/python - <<PY
import torch
def cmp(a, b, tag):
    x = torch.load(a, weights_only=False); y = torch.load(b, weights_only=False)
    rows = []
    for i, (p, q) in enumerate(zip(x["blocks"], y["blocks"])):
        d = {k: float((p[k].double() - q[k].double()).abs().max()) for k in ("hydro_u", "scalar_s", "hydro_u_total")}
        rel = float((p["hydro_u"].double() - q["hydro_u"].double()).abs().max() / p["hydro_u"].double().abs().max())
        rows.append(f"panel{i}: hydro_u {d['hydro_u']:.3e} (rel {rel:.2e}) scalar_s {d['scalar_s']:.3e} total {d['hydro_u_total']:.3e}")
    same = all(torch.equal(p[k], q[k]) for p, q in zip(x["blocks"], y["blocks"]) for k in ("hydro_u", "scalar_s", "hydro_u_total"))
    print(f"GRAPH_VS_EAGER {tag}: {'bitwise identical' if same else 'DIFFERENT'}; " + "; ".join(rows))
cmp("$Q/states/sphere_head_on_keyon64.pt", "$Q/states/sphere_head_on_keyon64_eager.pt", "head 6da3c4f0 filter on")
cmp("$Q/states/sphere_main_on_keyon64.pt", "$Q/states/sphere_main_on_keyon64_eager.pt", "main 8ae4aab0 filter on")
cmp("$Q/states/sphere_head_on_keyon64.pt", "$Q/states/sphere_main_on_keyon64.pt", "head vs main, cuda-graph, filter on (fix effect)")
PY
echo "SPHEREEAGER_DONE $(date -u +%FT%TZ)"
