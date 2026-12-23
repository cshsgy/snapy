#!/bin/bash
# Xi 1797989766 points 1 and 3: (a) zero-noise 12-step runs on the raw, exp-rebuilt and lin-rebuilt columns, cfl 0.5 no filter -> spurious max|w|;
# (b) filter-strength demonstration at one forced step (286.33 s): no filter / filter with deck cfl 1.5 / filter with deck cfl 1.8, 3 steps each, same noise.
source /home/sam/.local/share/slack-agents/ziwei/workspace/aam/jw06trial/box/env.sh
cd /tmp
for c in a13_day9_column a13_day9_column_exp a13_day9_column_lin; do
  echo "BALANCE $c $(date -u +%FT%TZ)"
  $PY $B/run_box.py --out $B/smoke/bal_$c --column $B/$c.json --noise-w 0 --noise-T 0 --max-steps 12 --flush-every 1 --dump-every 12 2>&1 | grep -E "^STEP|^\{\"steps|^REDO|Error|error" | tail -14; echo "BALANCE_RC=${PIPESTATUS[0]}"
done
for s in "nofilter:{}:{}" "cfl15:{\"acoustic-filter\": true}:{\"cfl\": 1.5}" "cfl18:{\"acoustic-filter\": true}:{\"cfl\": 1.8}"; do
  IFS=: read name dyn intg <<< "$s"
  echo "STRENGTH $name $(date -u +%FT%TZ)"
  $PY $B/run_box.py --out $B/smoke/str_$name --column $B/a13_day9_column.json --dynamics "$dyn" --integration "$intg" --force-dt 286.0 --max-steps 3 --flush-every 1 --dump-every 1 2>&1 | grep -E "^STEP|^\{\"steps|^REDO|Error|error" | tail -5; echo "STRENGTH_RC=${PIPESTATUS[0]}"
done
echo "BALANCE_SMOKE_DONE $(date -u +%FT%TZ)"
