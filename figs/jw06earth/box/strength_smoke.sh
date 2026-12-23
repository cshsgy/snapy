#!/bin/bash
# Xi 1797989766 point 3: same forced step (286.0 s) with no filter, filter at deck cfl 1.5, filter at deck cfl 1.8; plus run 2's own full step.
source /home/sam/.local/share/slack-agents/ziwei/workspace/aam/jw06trial/box/env.sh
cd /tmp
run_one() { name=$1; dyn=$2; intg=$3; fd=$4
  echo "STRENGTH $name $(date -u +%FT%TZ)"
  $PY $B/run_box.py --out $B/smoke/str_$name --column $B/a13_day9_column.json --dynamics "$dyn" --integration "$intg" $fd --max-steps 3 --flush-every 1 --dump-every 1 2>&1 | grep -E "^STEP|^\{\"steps|^REDO|Error|error" | tail -5; echo "STRENGTH_RC=${PIPESTATUS[0]}"; }
run_one nofilter '{}' '{}' "--force-dt 286.0"
run_one cfl15 '{"acoustic-filter": true}' '{"cfl": 1.5}' "--force-dt 286.0"
run_one cfl18 '{"acoustic-filter": true}' '{"cfl": 1.8}' "--force-dt 286.0"
run_one cfl15full '{"acoustic-filter": true}' '{"cfl": 1.5}' ""
echo "STRENGTH_SMOKE_DONE $(date -u +%FT%TZ)"
