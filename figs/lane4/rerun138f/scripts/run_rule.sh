#!/bin/bash
# lane-4 rule pass at 138f74f9: waits for CHAINL4C_DONE, then runs Jiachen's gates_l4_rule.py (728e28a8, sha256 5957d6c6...) on the existing pkg_l4c_cpu / pkg_l4c_cu packages.
# moist arms (my decks) CPU + CUDA x2; dry arms (--dry) CPU + CUDA x1; injected-eps keyon32 on CPU for both decks.
W=$WS; E=$W/aam/lane4c; L=$W/aam/lane4; T=$W/dev/snapy-l4c; R=$E/driver/gates_l4_rule.py
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
echo "RULE_WAIT_START $(date -u +%FT%TZ)"
for i in $(seq 1 360); do grep -q CHAINL4C_DONE $E/logs/chain.log && break; sleep 30; done
grep -q CHAINL4C_DONE $E/logs/chain.log || { echo "RULE_TIMEOUT waiting for chain"; exit 7; }
echo "RULE_START $(date -u +%FT%TZ) driver_sha256=$(sha256sum $R | cut -c1-16) head=$(git -C $T rev-parse HEAD)"
mkdir -p $E/results/rule $E/driver/decks_moist $E/driver/decks_dry
run() { # dev pkg arm tag extra...
  local dev=$1 pkg=$2 arm=$3 tag=$4; shift 4
  local cvd=0; [ $dev = cpu ] && cvd=
  CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$E/$pkg:$HP:$KP $VENV/bin/python $R --snapy $T --arm $arm --device $dev --steps 100 "$@" --out $E/results/rule/${tag}.json > $E/logs/rule_${tag}.log 2>&1
  echo "RULE $tag exit=$? $(grep L4GATES_RESULT $E/logs/rule_${tag}.log)"
}
for arm in keyoff64 keyon32 keyon32tr32; do run cpu pkg_l4c_cpu $arm ${arm}_cpu --deckdir $E/driver/decks_moist; done
for arm in keyoff64 keyon32 keyon32tr32; do run cpu pkg_l4c_cpu $arm dry_${arm}_cpu --dry --deckdir $E/driver/decks_dry; done
for eps in 1.0e-4 1.4e-4 1.0e-3; do run cpu pkg_l4c_cpu keyon32 inj${eps}_moist_cpu --inject-eps $eps; run cpu pkg_l4c_cpu keyon32 inj${eps}_dry_cpu --dry --inject-eps $eps; done
for arm in keyoff64 keyon32 keyon32tr32; do cmp $E/driver/decks_moist/$arm.yaml $L/decks/$arm.yaml && echo "DECK_MOIST_IDENTICAL $arm"; cmp $E/driver/decks_dry/$arm.yaml $E/driver/decks/dry-$arm.yaml && echo "DECK_DRY_IDENTICAL $arm"; done
echo "RULE_CPU_DONE $(date -u +%FT%TZ)"
for runn in 1 2; do for arm in keyoff64 keyon32 keyon32tr32; do run cuda pkg_l4c_cu $arm ${arm}_cuda_run$runn; done; done
for arm in keyoff64 keyon32 keyon32tr32; do run cuda pkg_l4c_cu $arm dry_${arm}_cuda; done
echo "RULE_DONE $(date -u +%FT%TZ)"
