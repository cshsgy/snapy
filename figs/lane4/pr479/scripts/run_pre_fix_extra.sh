#!/bin/bash
# Pre-fix extras at caab0612 requested in ROUND-2 (Xinyue 1798040518, Jiachen 1798040528, Xi 1798040547):
# 1. idle-GPU back-to-back sphere timing head vs main (four arms) + straka graph timing; 2. gate-deck final states (three driver arms,
# moist + dry, CUDA then CPU) and short Straka states (four arms) at caab0612 for the fix-head bitwise comparison; 3. rest step-1 "where" on head and main.
W=$WS; Q=$W/aam/lane4c/479; T=$W/dev/snapy-479; TM=$W/dev/snapy-main29; D=$W/aam/lane4c/driver
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
R=$Q/results/prefix; ST=$Q/states/prefix; mkdir -p $R $ST $Q/logs/prefix
echo "PREFIX_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD) main=$(git -C $TM rev-parse HEAD)"
py() { local dev=$1 pkg=$2 tag=$3 script=$4; shift 4; local cvd=0; [ $dev = cpu ] && cvd=
  cd /tmp && CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$Q/$pkg:$HP:$KP $VENV/bin/python $script "$@" > $Q/logs/prefix/$tag.log 2>&1; local rc=$?
  echo "RUN $tag exit=$rc $(grep -h -E 'L4GATES_RESULT|L4GRAPH_RESULT|L4SEAM_RESULT|L4STRAKA_RESULT|L4RR_RESULT' $Q/logs/prefix/$tag.log | tail -1)"; }
# 1. idle GPU, alternating head/main per arm, nothing else running
for arm in keyon32 keyon64 keyoff64 keyon32tr32; do
  py cuda pkg_479_cu seam_idle_head_$arm $Q/seam_state_l4.py --snapy $T --arm $arm --steps 10 --out $R/seam_idle_head_$arm.json --state-out $ST/seam_idle_head_$arm.pt
  py cuda pkg_main29_cu seam_idle_main_$arm $Q/seam_state_l4.py --snapy $TM --arm $arm --steps 10 --out $R/seam_idle_main_$arm.json --state-out $ST/seam_idle_main_$arm.pt
done
for arm in keyon64 keyoff64 keyon32tr32 keyon32; do
  py cuda pkg_479_cu graph_idle_head_$arm $Q/graph_count_l4.py --snapy $T --device cuda --steps 20 --deck straka --arm $arm --limiter off --out $R/graph_idle_head_$arm.json
  py cuda pkg_main29_cu graph_idle_main_$arm $Q/graph_count_l4.py --snapy $TM --device cuda --steps 20 --deck straka --arm $arm --limiter off --out $R/graph_idle_main_$arm.json
done
echo "PREFIX_IDLE_DONE $(date -u +%FT%TZ)"
# 2. states at caab0612: gate decks (driver copy with --state-out), CUDA then CPU; short Straka four arms
for arm in keyoff64 keyon32 keyon32tr32; do
  py cuda pkg_479_cu gates_state_moist_${arm}_cuda $Q/gates_state_l4.py --snapy $T --arm $arm --device cuda --steps 100 --out $R/gates_state_moist_${arm}_cuda.json --state-out $ST/gates_moist_${arm}_cuda.pt
  py cuda pkg_479_cu gates_state_dry_${arm}_cuda $Q/gates_state_l4.py --snapy $T --arm $arm --device cuda --steps 100 --dry --out $R/gates_state_dry_${arm}_cuda.json --state-out $ST/gates_dry_${arm}_cuda.pt
done
for arm in keyon32 keyon32tr32 keyon64 total64; do py cuda pkg_479_cu straka_short_${arm}_cuda $Q/straka_l4.py --snapy $T --arm $arm --device cuda --tlim 5 --deckdir $Q/decks/straka --out $R/straka_short_${arm}_cuda.json --state-out $ST/straka_short_${arm}_cuda.pt; done
echo "PREFIX_GPU_DONE $(date -u +%FT%TZ)"
for arm in keyoff64 keyon32 keyon32tr32; do
  py cpu pkg_479_cpu gates_state_moist_${arm}_cpu $Q/gates_state_l4.py --snapy $T --arm $arm --device cpu --steps 100 --deckdir $Q/decks/moist --out $R/gates_state_moist_${arm}_cpu.json --state-out $ST/gates_moist_${arm}_cpu.pt
  py cpu pkg_479_cpu gates_state_dry_${arm}_cpu $Q/gates_state_l4.py --snapy $T --arm $arm --device cpu --steps 100 --dry --deckdir $Q/decks/dry --out $R/gates_state_dry_${arm}_cpu.json --state-out $ST/gates_dry_${arm}_cpu.pt
done
for arm in keyon32 keyon32tr32 keyon64 total64; do py cpu pkg_479_cpu straka_short_${arm}_cpu $Q/straka_l4.py --snapy $T --arm $arm --device cpu --tlim 5 --deckdir $Q/decks/straka --out $R/straka_short_${arm}_cpu.json --state-out $ST/straka_short_${arm}_cpu.pt; done
# 3. rest step-1 where: head and main, keyon32 + keyon32tr32, CPU, 5 steps
for arm in keyon32 keyon32tr32; do
  py cpu pkg_479_cpu rr_where_head_$arm $Q/rest_restart_l4.py --snapy $T --arm $arm --device cpu --steps 5 --moving-steps 2 --post-steps 2 --rest-mode zero-departure --workdir $Q/restart_work/where_head_$arm --out $R/rr_where_head_$arm.json
  py cpu pkg_main29_cpu rr_where_main_$arm $Q/rest_restart_l4.py --snapy $TM --arm $arm --device cpu --steps 5 --moving-steps 2 --post-steps 2 --rest-mode zero-departure --workdir $Q/restart_work/where_main_$arm --out $R/rr_where_main_$arm.json
done
py cuda pkg_479_cu rr_where_head_keyon32_cuda $Q/rest_restart_l4.py --snapy $T --arm keyon32 --device cuda --steps 5 --moving-steps 2 --post-steps 2 --rest-mode zero-departure --workdir $Q/restart_work/where_head_keyon32_cuda --out $R/rr_where_head_keyon32_cuda.json
echo "PREFIX_DONE $(date -u +%FT%TZ)"
