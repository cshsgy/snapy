#!/bin/bash
# #479 CUDA seat at the merged head caab0612 (main 29df4491 + lane-4 patch): builds (479 CPU/CUDA, main29 CPU/CUDA for
# key-off bitwise), then the lane-4 test, gate arms (rule driver 728e28a8), key-off bitwise, block-boundary spot check,
# rest-and-restart and moving Straka. Markers: BUILD_*_EXIT, RUN <tag> exit=, PHASE_*_DONE, RUN479_DONE.
W=$WS; Q=$W/aam/lane4c/479; S=$W/dev/snapy; L=$W/aam/lane4; D=$W/aam/lane4c/driver
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
HEAD=caab0612e956259a4c06b834034ac55f3ebf9ddf; MAIN=29df44912e0b43b726fe854d5a616c60eae3e3d5
T479=$W/dev/snapy-479; TM=$W/dev/snapy-main29
echo "RUN479_START $(date -u +%FT%TZ) head=$HEAD main=$MAIN"
[ -d $T479 ] || git -C $S worktree add -q --detach $T479 $HEAD; [ -d $TM ] || git -C $S worktree add -q --detach $TM $MAIN
echo "WT479 $(git -C $T479 rev-parse HEAD) tree $(git -C $T479 rev-parse HEAD^{tree}); WTMAIN $(git -C $TM rev-parse HEAD)"
build() { # tree tag
  local T=$1 tag=$2
  CUDA_VISIBLE_DEVICES= cmake -S $T -B $T/build-cpu -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DUCX=OFF -DNETCDF=ON -DNETCDF_INCLUDES=$W/aam/deps/netcdf/include -DNETCDF_LIBRARIES=$NCL/libnetcdf-3622e713.so.22 "-DCMAKE_PREFIX_PATH=$PFX" "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--copy-dt-needed-entries -Wl,-rpath-link,$NCL" -DPython3_EXECUTABLE=$VENV/bin/python > $Q/logs/cfg_cpu_$tag.log 2>&1; echo "CFG_CPU_${tag}_EXIT=$?"
  CUDA_VISIBLE_DEVICES= nice -n 10 cmake --build $T/build-cpu -j 20 > $Q/logs/build_cpu_$tag.log 2>&1; rc=$?; echo "BUILD_CPU_${tag}_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/build_cpu_$tag.log
  cd $T; ln -sfn $NCL/libnetcdf-3622e713.so.22 build-cpu/lib/libnetcdf.so; ln -sfn build-cpu build; rm -rf build-cpu/lib.linux-* build-cpu/temp.linux-*; rm -rf $Q/pkg_${tag}_cpu
  CUDA_VISIBLE_DEVICES= $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_${tag}_cpu . > $Q/logs/pkg_cpu_$tag.log 2>&1; echo "PIP_CPU_${tag}_EXIT=$?"
  cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH=$Q/pkg_${tag}_cpu:$HP:$KP $VENV/bin/python -c "import snapy; print('PKG_${tag}_CPU_IMPORT_OK')"
  cd $T; cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $Q/logs/cfg_cu_$tag.log 2>&1; echo "CFG_CU_${tag}_EXIT=$?"
  nice -n 10 cmake --build $T/build-cu -j 20 > $Q/logs/build_cu_$tag.log 2>&1; rc=$?; echo "BUILD_CU_${tag}_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/build_cu_$tag.log
  mkdir -p $T/build-cu/lib; ln -sfn $NCL/libnetcdf-3622e713.so.22 $T/build-cu/lib/libnetcdf.so; cd $T; ln -sfn build-cu build; rm -rf build-cu/lib.linux-* build-cu/temp.linux-*; rm -rf $Q/pkg_${tag}_cu
  $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_${tag}_cu . > $Q/logs/pkg_cu_$tag.log 2>&1; echo "PIP_CU_${tag}_EXIT=$?"
  cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_${tag}_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('PKG_${tag}_CU_IMPORT_OK', torch.cuda.is_available())"
}
build $T479 479; build $TM main29
echo "PHASE_BUILDS_DONE $(date -u +%FT%TZ)"
py() { # dev pkg logname script args...
  local dev=$1 pkg=$2 tag=$3 script=$4; shift 4; local cvd=0; [ $dev = cpu ] && cvd=
  cd /tmp && CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$Q/$pkg:$HP:$KP $VENV/bin/python $script "$@" > $Q/logs/$tag.log 2>&1; local rc=$?
  echo "RUN $tag exit=$rc $(grep -h -E 'L4GATES_RESULT|L4BB_RESULT|L4RR_RESULT|L4STRAKA_RESULT|key-on FP32|AssertionError' $Q/logs/$tag.log | tail -2 | tr '\n' ' ')"
}
# 1. the lane-4 test (CPU inside the test): GREEN at the head, RED at main
py cpu pkg_479_cpu test_lane4_head $T479/tests/test_perturbation_tracer_register.py
py cpu pkg_main29_cpu test_lane4_main $T479/tests/test_perturbation_tracer_register.py
# 2. gate arms, rule driver, moist + dry: CPU once, CUDA x2 (head); keyoff64 also on main29 for the JSON bitwise compare
for arm in keyoff64 keyon32 keyon32tr32; do
  py cpu pkg_479_cpu gates_${arm}_cpu $D/gates_l4_rule.py --snapy $T479 --arm $arm --device cpu --steps 100 --deckdir $Q/decks/moist --out $Q/results/gates_${arm}_cpu.json
  py cpu pkg_479_cpu gates_dry_${arm}_cpu $D/gates_l4_rule.py --snapy $T479 --arm $arm --device cpu --steps 100 --dry --deckdir $Q/decks/dry --out $Q/results/gates_dry_${arm}_cpu.json
done
for r in 1 2; do for arm in keyoff64 keyon32 keyon32tr32; do
  py cuda pkg_479_cu gates_${arm}_cuda_run$r $D/gates_l4_rule.py --snapy $T479 --arm $arm --device cuda --steps 100 --out $Q/results/gates_${arm}_cuda_run$r.json
  py cuda pkg_479_cu gates_dry_${arm}_cuda_run$r $D/gates_l4_rule.py --snapy $T479 --arm $arm --device cuda --steps 100 --dry --out $Q/results/gates_dry_${arm}_cuda_run$r.json
done; done
py cpu pkg_main29_cpu gates_keyoff64_cpu_main $D/gates_l4_rule.py --snapy $TM --arm keyoff64 --device cpu --steps 100 --out $Q/results/gates_keyoff64_cpu_main.json
py cuda pkg_main29_cu gates_keyoff64_cuda_main $D/gates_l4_rule.py --snapy $TM --arm keyoff64 --device cuda --steps 100 --out $Q/results/gates_keyoff64_cuda_main.json
py cpu pkg_main29_cpu gates_dry_keyoff64_cpu_main $D/gates_l4_rule.py --snapy $TM --arm keyoff64 --device cpu --steps 100 --dry --out $Q/results/gates_dry_keyoff64_cpu_main.json
py cuda pkg_main29_cu gates_dry_keyoff64_cuda_main $D/gates_l4_rule.py --snapy $TM --arm keyoff64 --device cuda --steps 100 --dry --out $Q/results/gates_dry_keyoff64_cuda_main.json
# 3. key-off bitwise on the final state: bb_l4.py keyoff64 nb2=1 +u2 on head and main, CPU + CUDA (+ nb2=2 head)
for dev in cpu cuda; do for pk in 479 main29; do
  py $dev pkg_${pk}_$([ $dev = cpu ] && echo cpu || echo cu) bb_keyoff64_p_nb1_${dev}_$pk $W/aam/lane4c/419/bb_l4.py --snapy $([ $pk = 479 ] && echo $T479 || echo $TM) --arm keyoff64 --device $dev --nb2 1 --wind 10 --steps 100 --out $Q/results/bb_keyoff64_p_nb1_${dev}_$pk.json --state-out $Q/states/bb_keyoff64_p_nb1_${dev}_$pk.pt
done; done
for w in 10 -10; do ws=p; [ $w = -10 ] && ws=m; py cuda pkg_479_cu bb_keyon32_${ws}_nb2_cuda $W/aam/lane4c/419/bb_l4.py --snapy $T479 --arm keyon32 --device cuda --nb2 2 --wind $w --steps 100 --out $Q/results/bb_keyon32_${ws}_nb2_cuda.json --state-out $Q/states/bb_keyon32_${ws}_nb2_cuda.pt; done
echo "PHASE_GATES_DONE $(date -u +%FT%TZ)"
# 4. rest-and-restart: three arms x three rest modes, CPU + CUDA
for dev in cpu cuda; do pk=pkg_479_cpu; [ $dev = cuda ] && pk=pkg_479_cu; for arm in keyoff64 keyon32 keyon32tr32; do for mode in zero-departure reference formula; do
  py $dev $pk rr_${arm}_${mode}_${dev} $Q/rest_restart_l4.py --snapy $T479 --arm $arm --device $dev --steps 100 --moving-steps 20 --post-steps 20 --rest-mode $mode --workdir $Q/restart_work/${arm}_${mode}_${dev} --out $Q/results/rr_${arm}_${mode}_${dev}.json
done; done; done
echo "PHASE_RR_DONE $(date -u +%FT%TZ)"
# 5. moving Straka: four arms on CUDA, then CPU; compare
for dev in cuda cpu; do pk=pkg_479_cu; [ $dev = cpu ] && pk=pkg_479_cpu; for arm in keyon32 keyon32tr32 keyon64 total64; do
  py $dev $pk straka_${arm}_${dev} $Q/straka_l4.py --snapy $T479 --arm $arm --device $dev --tlim 300 --deckdir $Q/decks/straka --out $Q/results/straka_${arm}_${dev}.json --state-out $Q/states/straka_${arm}_${dev}.pt
done; $VENV/bin/python $Q/compare_straka.py $Q $dev > $Q/results/compare_straka_${dev}.txt 2>&1; echo "COMPARE_STRAKA_${dev}_EXIT=$?"; cat $Q/results/compare_straka_${dev}.txt; done
echo "RUN479_DONE $(date -u +%FT%TZ)"
