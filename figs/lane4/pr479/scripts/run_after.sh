#!/bin/bash
# #479 fix-head reruns. Usage: ./run_after.sh <fix head sha>. Fetches the sha into dev/snapy-479 (detached), lists the diff vs
# caab0612, rebuilds CPU + CUDA in the same build dirs (one cmake --build each), refreshes pkg_479_{cpu,cu}, then: lane-4 test (CPU),
# key-off bitwise vs main (gates JSON moist+dry CPU/CUDA + bb states CPU/CUDA), graph counts (straka keyon32/keyon32tr32/keyon64 lim off,
# gate keyon32), seam four arms + per-panel compare vs seam_before_<arm>.pt, keyon32 gate CUDA once. Markers: AFTER_* / RUN <tag> exit=.
W=$WS; Q=$W/aam/lane4c/479; S=$W/dev/snapy; D=$W/aam/lane4c/driver
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
FIX=$1; BASE=caab0612e956259a4c06b834034ac55f3ebf9ddf; T=$W/dev/snapy-479; TM=$W/dev/snapy-main29
[ -n "$FIX" ] || { echo "usage: run_after.sh <sha>"; exit 2; }
R=$Q/results/after; ST=$Q/states/after; mkdir -p $R $ST $Q/logs/after
echo "AFTER_START $(date -u +%FT%TZ) fix=$FIX"
git -C $S fetch -q origin pull/479/head && git -C $T checkout -q --detach $FIX || { echo "AFTER_CHECKOUT_FAIL"; exit 3; }
echo "AFTER_HEAD $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"
git -C $T diff --stat $BASE $FIX | tee $R/diff_stat_vs_caab0612.txt; git -C $T diff $BASE $FIX > $R/diff_vs_caab0612.patch; git -C $T log --format='%h %an %s' $BASE..$FIX | tee $R/log_vs_caab0612.txt
cd $T; ln -sfn build-cpu build
CUDA_VISIBLE_DEVICES= nice -n 10 cmake --build $T/build-cpu -j 20 > $Q/logs/after/build_cpu.log 2>&1; rc=$?; echo "BUILD_CPU_after_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/after/build_cpu.log
rm -rf build-cpu/lib.linux-* build-cpu/temp.linux-* $Q/pkg_479_cpu; CUDA_VISIBLE_DEVICES= $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_479_cpu . > $Q/logs/after/pkg_cpu.log 2>&1; echo "PIP_CPU_after_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH=$Q/pkg_479_cpu:$HP:$KP $VENV/bin/python -c "import snapy; print('PKG_after_CPU_IMPORT_OK')"
cd $T; ln -sfn build-cu build
nice -n 10 cmake --build $T/build-cu -j 20 > $Q/logs/after/build_cu.log 2>&1; rc=$?; echo "BUILD_CU_after_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/after/build_cu.log
rm -rf build-cu/lib.linux-* build-cu/temp.linux-* $Q/pkg_479_cu; $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_479_cu . > $Q/logs/after/pkg_cu.log 2>&1; echo "PIP_CU_after_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_479_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('PKG_after_CU_IMPORT_OK', torch.cuda.is_available())"
echo "AFTER_BUILDS_DONE $(date -u +%FT%TZ)"
py() { local dev=$1 pkg=$2 tag=$3 script=$4; shift 4; local cvd=0; [ $dev = cpu ] && cvd=
  cd /tmp && CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$Q/$pkg:$HP:$KP $VENV/bin/python $script "$@" > $Q/logs/after/$tag.log 2>&1; local rc=$?
  echo "RUN $tag exit=$rc $(grep -h -E 'L4GATES_RESULT|L4BB_RESULT|L4GRAPH_RESULT|L4SEAM_RESULT|key-on FP32|AssertionError|passed|failed' $Q/logs/after/$tag.log | tail -2 | tr '\n' ' ')"; }
py cpu pkg_479_cpu test_lane4_fix $T/tests/test_perturbation_tracer_register.py
# the new wall-booking / seam tests if present (pytest on the tests dir diff files)
for f in $(git -C $T diff --name-only $BASE $FIX | grep '^tests/.*\.py$'); do py cpu pkg_479_cpu pytest_$(basename $f .py) -m pytest -q $T/$f; done
for arm in keyoff64; do
  py cpu pkg_479_cpu gates_${arm}_cpu $D/gates_l4_rule.py --snapy $T --arm $arm --device cpu --steps 100 --deckdir $Q/decks/moist --out $R/gates_${arm}_cpu.json
  py cpu pkg_479_cpu gates_dry_${arm}_cpu $D/gates_l4_rule.py --snapy $T --arm $arm --device cpu --steps 100 --dry --deckdir $Q/decks/dry --out $R/gates_dry_${arm}_cpu.json
  py cuda pkg_479_cu gates_${arm}_cuda $D/gates_l4_rule.py --snapy $T --arm $arm --device cuda --steps 100 --out $R/gates_${arm}_cuda.json
  py cuda pkg_479_cu gates_dry_${arm}_cuda $D/gates_l4_rule.py --snapy $T --arm $arm --device cuda --steps 100 --dry --out $R/gates_dry_${arm}_cuda.json
done
for dev in cpu cuda; do py $dev pkg_479_$([ $dev = cpu ] && echo cpu || echo cu) bb_keyoff64_p_nb1_${dev} $W/aam/lane4c/419/bb_l4.py --snapy $T --arm keyoff64 --device $dev --nb2 1 --wind 10 --steps 100 --out $R/bb_keyoff64_p_nb1_${dev}.json --state-out $ST/bb_keyoff64_p_nb1_${dev}.pt; done
py cuda pkg_479_cu gates_keyon32_cuda $D/gates_l4_rule.py --snapy $T --arm keyon32 --device cuda --steps 100 --out $R/gates_keyon32_cuda.json
py cuda pkg_479_cu gates_dry_keyon32_cuda $D/gates_l4_rule.py --snapy $T --arm keyon32 --device cuda --steps 100 --dry --out $R/gates_dry_keyon32_cuda.json
echo "AFTER_GATES_DONE $(date -u +%FT%TZ)"
# --- states vs caab0612 (Xi's condition): gate decks four arms x moist/dry x CUDA/CPU, short Straka four arms, then STATECMP
for arm in keyoff64 keyon32 keyon32tr32 keyon64; do
  py cuda pkg_479_cu gates_state_moist_${arm}_cuda $Q/gates_state_l4.py --snapy $T --arm $arm --device cuda --steps 100 --out $R/gates_state_moist_${arm}_cuda.json --state-out $ST/gates_moist_${arm}_cuda.pt
  py cuda pkg_479_cu gates_state_dry_${arm}_cuda $Q/gates_state_l4.py --snapy $T --arm $arm --device cuda --steps 100 --dry --out $R/gates_state_dry_${arm}_cuda.json --state-out $ST/gates_dry_${arm}_cuda.pt
done
for arm in keyon32 keyon32tr32 keyon64 total64; do py cuda pkg_479_cu straka_short_${arm}_cuda $Q/straka_l4.py --snapy $T --arm $arm --device cuda --tlim 5 --deckdir $Q/decks/straka --out $R/straka_short_${arm}_cuda.json --state-out $ST/straka_short_${arm}_cuda.pt; done
for arm in keyoff64 keyon32 keyon32tr32 keyon64; do
  py cpu pkg_479_cpu gates_state_moist_${arm}_cpu $Q/gates_state_l4.py --snapy $T --arm $arm --device cpu --steps 100 --deckdir $Q/decks/moist --out $R/gates_state_moist_${arm}_cpu.json --state-out $ST/gates_moist_${arm}_cpu.pt
  py cpu pkg_479_cpu gates_state_dry_${arm}_cpu $Q/gates_state_l4.py --snapy $T --arm $arm --device cpu --steps 100 --dry --deckdir $Q/decks/dry --out $R/gates_state_dry_${arm}_cpu.json --state-out $ST/gates_dry_${arm}_cpu.pt
done
for arm in keyon32 keyon32tr32 keyon64 total64; do py cpu pkg_479_cpu straka_short_${arm}_cpu $Q/straka_l4.py --snapy $T --arm $arm --device cpu --tlim 5 --deckdir $Q/decks/straka --out $R/straka_short_${arm}_cpu.json --state-out $ST/straka_short_${arm}_cpu.pt; done
$VENV/bin/python - <<PY
import torch, glob, os, json
def walk(x, y):
    if isinstance(x, dict): return set(x) == set(y) and all(walk(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(walk(p, q) for p, q in zip(x, y))
    if torch.is_tensor(x): return torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x.cpu(), y.cpu())
    return x == y
for f in sorted(glob.glob('$ST/gates_*.pt') + glob.glob('$ST/straka_short_*.pt')):
    ref = os.path.join('$Q/states/prefix', os.path.basename(f))
    if not os.path.exists(ref): print('STATECMP', os.path.basename(f), 'NO_REFERENCE'); continue
    a = torch.load(f, weights_only=False); b = torch.load(ref, weights_only=False)
    print('STATECMP', os.path.basename(f), 'identical' if walk(a, b) else 'DIFFERENT')
for name in ('moist', 'dry'):
    for dev in ('cpu', 'cuda'):
        for arm in ('keyoff64', 'keyon32', 'keyon32tr32', 'keyon64'):
            a = '$R/gates_state_%s_%s_%s.json' % (name, arm, dev); b = '$Q/results/prefix/gates_state_%s_%s_%s.json' % (name, arm, dev)
            if os.path.exists(a) and os.path.exists(b):
                ja, jb = json.load(open(a)), json.load(open(b)); print('DECKSHA', name, arm, dev, 'same' if ja['deck_sha256'] == jb['deck_sha256'] else 'DIFFERENT', ja['deck_sha256'][:12])
PY
echo "AFTER_STATES_DONE $(date -u +%FT%TZ)"
# --- rest step-1 where at the fix head
py cpu pkg_479_cpu rr_where_fix_keyon32 $Q/rest_restart_l4.py --snapy $T --arm keyon32 --device cpu --steps 5 --moving-steps 2 --post-steps 2 --rest-mode zero-departure --workdir $Q/restart_work/where_fix_keyon32 --out $R/rr_where_fix_keyon32.json
py cuda pkg_479_cu rr_where_fix_keyon32_cuda $Q/rest_restart_l4.py --snapy $T --arm keyon32 --device cuda --steps 5 --moving-steps 2 --post-steps 2 --rest-mode zero-departure --workdir $Q/restart_work/where_fix_keyon32_cuda --out $R/rr_where_fix_keyon32_cuda.json
# --- booking tests from the diff: ctest in build-cu and build-cpu, verbose, totals captured in the logs
for f in $(git -C $T diff --name-only $BASE $FIX | grep -E '^tests/.*\.(cpp|cu)$'); do
  base=$(basename $f); base=${base%.*}
  for bd in build-cu build-cpu; do
    names=$(ctest --test-dir $T/$bd -N 2>/dev/null | grep -oE "Test +#[0-9]+: [^ ]+" | awk '{print $3}' | grep -i "${base#test_}" | tr '\n' '|' | sed 's/|$//')
    if [ -n "$names" ]; then ctest --test-dir $T/$bd -R "^(${names})" -V > $Q/logs/after/ctest_${bd}_${base}.log 2>&1; echo "CTEST $bd $base names=$names exit=$? $(grep -ciE 'passed|failed' $Q/logs/after/ctest_${bd}_${base}.log) lines"; grep -iE 'book|total|rate|amount' $Q/logs/after/ctest_${bd}_${base}.log | head -20
    else echo "CTEST $bd $base NO_MATCHING_TEST (list: $(ctest --test-dir $T/$bd -N 2>/dev/null | grep -c 'Test #'))"; fi
  done
done
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do py cuda pkg_479_cu graph_after_straka_${arm}_limoff $Q/graph_count_l4.py --snapy $T --device cuda --steps 20 --deck straka --arm $arm --limiter off --out $R/graph_after_straka_${arm}_limoff.json; done
py cuda pkg_479_cu graph_after_gate_keyon32_limoff $Q/graph_count_l4.py --snapy $T --device cuda --steps 20 --deck gate --arm keyon32 --limiter off --out $R/graph_after_gate_keyon32_limoff.json
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do py cuda pkg_479_cu seam_after_${arm} $Q/seam_state_l4.py --snapy $T --arm $arm --steps 10 --out $R/seam_after_${arm}.json --state-out $ST/seam_after_${arm}.pt; done
py cuda pkg_479_cu seam_after_keyon32_run2 $Q/seam_state_l4.py --snapy $T --arm keyon32 --steps 10 --out $R/seam_after_keyon32_run2.json --state-out $ST/seam_after_keyon32_run2.pt
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do $VENV/bin/python $Q/compare_seam.py $Q/states/seam_before_$arm.pt $ST/seam_after_$arm.pt > $R/seam_cmp_${arm}_before_after.txt 2>&1; echo "SEAMCMP $arm $(cut -c1-120 $R/seam_cmp_${arm}_before_after.txt)"; done
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do $VENV/bin/python $Q/compare_seam.py $Q/states/prefix/seam_idle_head_$arm.pt $ST/seam_after_$arm.pt > $R/seam_cmp_${arm}_idlehead_after.txt 2>&1; echo "SEAMCMP idle-head $arm $(cut -c1-120 $R/seam_cmp_${arm}_idlehead_after.txt)"; done
for arm in keyon32 keyon64; do for r in 1 2; do
  py cuda pkg_479_cu seam_long_fix_${arm}_r$r $Q/seam_state_l4.py --snapy $T --arm $arm --steps 50 --out $R/seam_long_fix_${arm}_r$r.json
  py cuda pkg_main29_cu seam_long_mainagain_${arm}_r$r $Q/seam_state_l4.py --snapy $TM --arm $arm --steps 50 --out $R/seam_long_mainagain_${arm}_r$r.json
done; done
$VENV/bin/python $Q/compare_seam.py $ST/seam_after_keyon32.pt $ST/seam_after_keyon32_run2.pt > $R/seam_cmp_keyon32_run1_run2.txt 2>&1; echo "SEAMCMP keyon32 run1 vs run2 $(cut -c1-120 $R/seam_cmp_keyon32_run1_run2.txt)"
$VENV/bin/python - <<PY
import json,torch
def strip(d):
    if isinstance(d,dict): return {k:strip(v) for k,v in d.items() if k not in ('wall_s',)}
    if isinstance(d,list): return [strip(x) for x in d]
    return d
for name,main in (('gates_keyoff64_cpu','gates_keyoff64_cpu_main'),('gates_keyoff64_cuda','gates_keyoff64_cuda_main'),('gates_dry_keyoff64_cpu','gates_dry_keyoff64_cpu_main'),('gates_dry_keyoff64_cuda','gates_dry_keyoff64_cuda_main'),('bb_keyoff64_p_nb1_cpu','bb_keyoff64_p_nb1_cpu_main29'),('bb_keyoff64_p_nb1_cuda','bb_keyoff64_p_nb1_cuda_main29')):
    a=json.load(open('$R/'+name+'.json')); b=json.load(open('$Q/results/'+main+'.json')); print('KEYOFF_JSON',name,'identical' if strip(a)==strip(b) else 'DIFFERENT')
def walk(x,y):
    if isinstance(x,dict): return all(walk(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)): return all(walk(p,q) for p,q in zip(x,y))
    if torch.is_tensor(x): return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.cpu(),y.cpu())
    return x==y
for dev in ('cpu','cuda'):
    a=torch.load(f'$ST/bb_keyoff64_p_nb1_{dev}.pt',weights_only=False); b=torch.load(f'$Q/states/bb_keyoff64_p_nb1_{dev}_main29.pt',weights_only=False); print('KEYOFF_STATE',dev,'identical' if walk(a,b) else 'DIFFERENT')
PY
# --- Xinyue's probe (sha256 c68dfa2f) with the block on the GPU: fix head with -DCAND_C, main8a without (main8a already run: probe/out_main8a)
$Q/probe/build_probe.sh $T/build-cu fixhead -DCAND_C > $Q/probe/logs_fixhead.log 2>&1; echo "PROBE fixhead exit=$? $(grep -E 'PROBE_(COMPILE|LINK|RUN)_EXIT' $Q/probe/logs_fixhead.log | tr '\n' ' ')"
grep -E '^FULL key=1 tracer=auto|^MANUAL key=1 tracer=auto' $Q/probe/out_fixhead/run.log | sed 's/^/PROBE_FIX /'
grep -E '^FULL key=1 tracer=auto|^MANUAL key=1 tracer=auto' $Q/probe/out_main8a/run.log | sed 's/^/PROBE_MAIN /'
echo "AFTER_DONE $(date -u +%FT%TZ)"
