#!/bin/bash
# Xi 1798053536/1798053611: nsys profile of one filtered JW06 C48 FP64 step (scheme 9, filter cfl 1.5, restart day 9; the same settings as the timing, which ran EAGER) at 6da3c4f0 and at the final head 68685e3e (tree 57b84523), one session; plus ms/step from runs without nsys and one FP32-key timing attempt at both heads. Markers PROF_*.
W=$WS; Q=$W/aam/advlim470/pr480; P=$Q/prof; VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; PY=$VENV/bin/python
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
RS=$W/aam/jw06earth/run_s9/state_d09.pt; D=$P/run_jw06_nvtx.py; INTG='{"implicit-scheme": 9, "cfl": 1.5}'; DYN='{"acoustic-filter": true}'
echo "PROF_START $(date -u +%FT%TZ) nsys=$(nsys --version | head -1)"
for h in 6da3c4f0:$Q/pkg_480_6da3_cu final:$Q/pkg_480_cu; do n=${h%%:*}; pkg=${h#*:}
  # (a) ms/step without nsys, 14 steps, eager (as the timing runs)
  cd /tmp && PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $RS --out $P/out/plain_$n --days 5 --max-steps 14 --dump-hours 1000 --integration "$INTG" --dynamics "$DYN" > $P/logs/plain_$n.log 2>&1; echo "PROF_PLAIN $n rc=$? $(grep -E '^\{"steps"' $P/logs/plain_$n.log | tail -1 | cut -c1-160)"
  # (b) nsys, 12 steps, node-level graph trace (eager here, so no graphs expected)
  cd /tmp && PYTHONPATH=$pkg:$HP:$KP nsys profile -t cuda,nvtx --cuda-graph-trace=node --force-overwrite true -o $P/out/nsys_$n $PY $D --restart $RS --out $P/out/nsys_$n --days 5 --max-steps 12 --dump-hours 1000 --integration "$INTG" --dynamics "$DYN" > $P/logs/nsys_$n.log 2>&1; echo "PROF_NSYS $n rc=$? $(ls -la $P/out/nsys_$n.nsys-rep 2>/dev/null | awk '{print $5}') bytes"
  nsys stats --report nvtx_kern_sum,cuda_gpu_kern_sum --format csv --force-export true -o $P/out/stats_$n $P/out/nsys_$n.nsys-rep > $P/logs/stats_$n.log 2>&1; echo "PROF_STATS $n rc=$? $(ls $P/out/stats_${n}_* 2>/dev/null | tr '\n' ' ')"
  # (c) FP32 key timing attempt (precision float32 + perturbation on this deck), 14 steps eager
  cd /tmp && PYTHONPATH=$pkg:$HP:$KP $PY $D --restart $RS --out $P/out/fp32_$n --days 5 --max-steps 14 --dump-hours 1000 --integration "$INTG" --dynamics '{"acoustic-filter": true, "precision": "float32", "perturbation": true}' > $P/logs/fp32_$n.log 2>&1; rc=$?; echo "PROF_FP32 $n rc=$rc $(grep -E '^\{"steps"' $P/logs/fp32_$n.log | tail -1 | cut -c1-160)"; [ $rc -ne 0 ] && grep -m2 -iE 'error|refus' $P/logs/fp32_$n.log | cut -c1-200
done
echo "PROF_DONE $(date -u +%FT%TZ)"
