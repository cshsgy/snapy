#!/bin/bash
# #480 factor-reuse on/off timing at 25cf3931 (Xi 1798123505/1798123979): ON = pkg_480_cfl15_cu (head as pushed), OFF = pkg_480_noreuse_cu (implicit_hydro.cpp:363 reuse forced false).
# JW06 Earth C48 L26 FP64, restart day 9, scheme 9, acoustic filter on, cfl 1.5, six blocks, one L40S. Arms alternated. Markers R480T_*.
W=$WS; Q=$W/aam/advlim470/pr480; P=$Q/prof; R=$Q/results/reuse15; L=$Q/logs/reuse15; O=$R/out; mkdir -p $O $L
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
RS=$W/aam/jw06earth/run_s9/state_d09.pt; D=$P/run_jw06_nvtx.py; DYN='{"acoustic-filter": true}'
INTG_E='{"implicit-scheme": 9, "cfl": 1.5}'; INTG_G='{"implicit-scheme": 9, "cfl": 1.5, "execution": "cuda-graph", "execution-strict": true}'
PK_on=$Q/pkg_480_cfl15_cu; PK_off=$Q/pkg_480_noreuse_cu
echo "R480T_START $(date -u +%FT%TZ) nsys=$(nsys --version | head -1) gpu_other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
for a in on off; do v=PK_$a; echo "R480T_IMPORT $a $(cd /tmp && PYTHONPATH=${!v}:$HP:$KP $PY -c 'import snapy,os;print(os.path.dirname(snapy.__file__))' 2>&1 | tail -1)"; done
gpu_others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " "; }
run() { local tag=$1 pkg=$2 intg=$3 extra=$4; echo "R480T_GPU_BEFORE $tag others=[$(gpu_others)]"; cd /tmp && PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $RS --out $O/$tag --dump-hours 1000 --integration "$intg" --dynamics "$DYN" $extra > $L/$tag.log 2>&1; local rc=$?; echo "R480T_RUN $tag rc=$rc $(grep -E '^\{"steps"' $L/$tag.log | tail -1 | cut -c1-170)"; }
# A. eager wall, 14 steps, 5 alternated pairs (also gives state_final.pt per arm for the state comparison)
for rep in 1 2 3 4 5; do for a in on off; do v=PK_$a; run eager_${a}_r$rep ${!v} "$INTG_E" "--days 5 --max-steps 14"; done; done
echo "R480T_EAGER_DONE $(date -u +%FT%TZ)"
# B. final-state comparison of the two arms (eager, 14 steps, repeat 1 and repeat 2 of each arm for run-to-run reference)
$PY - <<PYEOF
import torch
def load(p): return torch.load(p, map_location="cpu", weights_only=False)
def cmp(a, b, tag):
    A=load(a); B=load(b); worst=0.0; lines=[]
    for i,(sa,sb) in enumerate(zip(A["states"],B["states"])):
        for k in sa:
            if not torch.is_tensor(sa[k]): continue
            d=(sa[k].double()-sb[k].double()).abs().max().item(); worst=max(worst,d); lines.append(f"block{i}/{k} max|diff| {d:.3e}")
    print(f"R480T_CMP {tag}: {'bitwise identical' if worst==0 else 'DIFFERENT'} max|diff| {worst:.3e}; cycles {A['cycle']} vs {B['cycle']}; retries {A['retries']} vs {B['retries']}")
    if worst: print("R480T_CMP_DETAIL " + " | ".join(lines))
O="$O"
cmp(f"{O}/eager_on_r1/state_final.pt", f"{O}/eager_off_r1/state_final.pt", "on vs off (eager, 14 steps, r1)")
cmp(f"{O}/eager_on_r1/state_final.pt", f"{O}/eager_on_r2/state_final.pt", "on r1 vs on r2 (run-to-run)")
cmp(f"{O}/eager_off_r1/state_final.pt", f"{O}/eager_off_r2/state_final.pt", "off r1 vs off r2 (run-to-run)")
PYEOF
# C. cuda-graph strict wall, 1 model day, 5 alternated pairs
for rep in 1 2 3 4 5; do for a in on off; do v=PK_$a; run graph_${a}_r$rep ${!v} "$INTG_G" "--days 1"; done; done
echo "R480T_GRAPH_DONE $(date -u +%FT%TZ)"
# D. nsys, 12 steps eager, 2 alternated pairs; stats export + sqlite
for rep in 1 2; do for a in on off; do v=PK_$a; n=nsys_${a}_r$rep; echo "R480T_GPU_BEFORE $n others=[$(gpu_others)]"
  cd /tmp && PYTHONPATH=${!v}:$HP:$KP nsys profile -t cuda,nvtx --cuda-graph-trace=node --force-overwrite true -o $O/$n $PY $D --restart $RS --out $O/${n}_run --days 5 --max-steps 12 --dump-hours 1000 --integration "$INTG_E" --dynamics "$DYN" > $L/$n.log 2>&1; echo "R480T_NSYS $n rc=$? $(ls -la $O/$n.nsys-rep 2>/dev/null | awk '{print $5}') bytes"
  nsys stats --report nvtx_kern_sum,cuda_gpu_kern_sum --format csv --force-export true -o $O/stats_$n $O/$n.nsys-rep > $L/stats_$n.log 2>&1; echo "R480T_STATS $n rc=$? sqlite=$(ls -la $O/$n.sqlite 2>/dev/null | awk '{print $5}')"
done; done
echo "R480T_NSYS_DONE $(date -u +%FT%TZ)"
$PY -I $Q/analyze_reuse15.py $O > $R/analysis.txt 2>&1; echo "R480T_ANALYSIS rc=$?"; sed 's/^/R480T_A /' $R/analysis.txt
echo "R480T_DONE $(date -u +%FT%TZ)"
