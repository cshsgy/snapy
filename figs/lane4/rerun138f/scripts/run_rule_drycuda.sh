#!/bin/bash
# fix: the CUDA dry loop in run_rule.sh omitted --dry (its dry_*_cuda.json are moist repeats). Rerun the three dry arms on CUDA with --dry.
W=$WS; E=$W/aam/lane4c; T=$W/dev/snapy-l4c; R=$E/driver/gates_l4_rule.py
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
mkdir -p $E/results/rule/moist_run3_mislabelled; for arm in keyoff64 keyon32 keyon32tr32; do mv $E/results/rule/dry_${arm}_cuda.json $E/results/rule/moist_run3_mislabelled/${arm}_cuda_run3.json; done
echo "DRYCUDA_START $(date -u +%FT%TZ)"
for arm in keyoff64 keyon32 keyon32tr32; do
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$E/pkg_l4c_cu:$HP:$KP $VENV/bin/python $R --snapy $T --arm $arm --device cuda --steps 100 --dry --deckdir $E/driver/decks_dry_cuda --out $E/results/rule/dry_${arm}_cuda.json > $E/logs/rule_dry_${arm}_cuda.log 2>&1
  echo "RULE dry_${arm}_cuda exit=$? $(grep L4GATES_RESULT $E/logs/rule_dry_${arm}_cuda.log)"
  cmp $E/driver/decks_dry_cuda/$arm.yaml $E/driver/decks/dry-$arm.yaml && echo "DECK_DRY_CUDA_IDENTICAL $arm"
done
echo "DRYCUDA_DONE $(date -u +%FT%TZ)"
