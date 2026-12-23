#!/bin/bash
# keyon64 gate-deck final states at caab0612 (moist + dry, CUDA + CPU), queued behind run_idle_long.sh so the idle timing stays clean.
W=$WS; Q=$W/aam/lane4c/479; T=$W/dev/snapy-479
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
R=$Q/results/prefix; ST=$Q/states/prefix; mkdir -p $R $ST $Q/logs/prefix
until grep -q IDLELONG_DONE $Q/logs_idle_long.log; do sleep 20; done
echo "K64_START $(date -u +%FT%TZ)"
py() { local dev=$1 tag=$2; shift 2; local cvd=0 pkg=pkg_479_cu; [ $dev = cpu ] && { cvd=; pkg=pkg_479_cpu; }
  cd /tmp && CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$Q/$pkg:$HP:$KP $VENV/bin/python $Q/gates_state_l4.py "$@" > $Q/logs/prefix/$tag.log 2>&1; echo "RUN $tag exit=$? $(grep -h L4GATES_RESULT $Q/logs/prefix/$tag.log | tail -1)"; }
py cuda gates_state_moist_keyon64_cuda --snapy $T --arm keyon64 --device cuda --steps 100 --out $R/gates_state_moist_keyon64_cuda.json --state-out $ST/gates_moist_keyon64_cuda.pt
py cuda gates_state_dry_keyon64_cuda --snapy $T --arm keyon64 --device cuda --steps 100 --dry --out $R/gates_state_dry_keyon64_cuda.json --state-out $ST/gates_dry_keyon64_cuda.pt
py cpu gates_state_moist_keyon64_cpu --snapy $T --arm keyon64 --device cpu --steps 100 --deckdir $Q/decks/moist --out $R/gates_state_moist_keyon64_cpu.json --state-out $ST/gates_moist_keyon64_cpu.pt
py cpu gates_state_dry_keyon64_cpu --snapy $T --arm keyon64 --device cpu --steps 100 --dry --deckdir $Q/decks/dry --out $R/gates_state_dry_keyon64_cpu.json --state-out $ST/gates_dry_keyon64_cpu.pt
echo "K64_DONE $(date -u +%FT%TZ)"
