#!/bin/bash
# #479 CUDA seat: three columns on the tracer deck (FP32@main, FP32@head, FP64@main), 10 and 100 steps, CUDA; plus CPU 100 steps. Waits for pkg_479. Markers COL_*.
W=$WS; L=$W/aam/lane4c; A=$L/arm; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs; PY=$W/.venv/bin/python
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
true
echo "COL2_START $(date -u +%FT%TZ) main=$(git -C $W/dev/snapy-main-5812 rev-parse HEAD) head=$(git -C $W/dev/snapy-479 rev-parse HEAD)"
D=$L/columns; mkdir -p $D
run() { local pk=$1 name=$2; shift 2; mkdir -p $D/$name; cd /tmp; PYTHONPATH=$pk:$HP:$KP $PY $A/arm_tracer.py "$@" --out $D/$name > $D/$name/run.log 2>&1 < /dev/null; echo "COL2_RUN $name rc=$? $(grep -E '^SUMMARY' $D/$name/run.log | python3 -c "import sys,json; s=json.loads(sys.stdin.read()[8:]); print({k:s[k] for k in ('negative_cell_stages','smin','rejected_steps','amount_rel_drift','amount_abs_drift','amount0','old_density_weighted_rel_drift','tracer_register','hydro_u_dtype','wall_s')})" 2>/dev/null)"; }
for dev in cuda cpu; do for n in 10 100; do
  run $L/pkg_main5812 fp32_main_${dev}_$n --precision float32 --steps $n --device $dev
  run $L/pkg_479      fp32_head_${dev}_$n --precision float32 --steps $n --device $dev
  run $L/pkg_main5812 fp64_main_${dev}_$n --precision float64 --steps $n --device $dev
  run $L/pkg_479      fp64_head_${dev}_$n --precision float64 --steps $n --device $dev
  echo "COL2_CMP $dev $n:"; $PY $A/compare_columns.py fp32_main=$D/fp32_main_${dev}_$n fp32_head=$D/fp32_head_${dev}_$n fp64_main=$D/fp64_main_${dev}_$n fp64_head=$D/fp64_head_${dev}_$n 2>&1 | tail -12
done; done
echo "COL2_DONE $(date -u +%FT%TZ)"
