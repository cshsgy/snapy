#!/bin/bash
source /home/sam/.local/share/slack-agents/ziwei/workspace/aam/jw06trial/box/env.sh
cd /tmp
echo "SMOKE1 $(date -u +%FT%TZ)"; $PY $B/run_box.py --out $B/smoke/case1 --max-steps 2 --flush-every 1 2>&1 | grep -vE "^\[|^  " | tail -8; echo "SMOKE1_RC=${PIPESTATUS[0]}"
echo "SMOKE2 $(date -u +%FT%TZ)"; $PY $B/run_box.py --out $B/smoke/case2 --dynamics '{"acoustic-filter": true}' --integration '{"cfl": 1.5}' --max-steps 2 --flush-every 1 2>&1 | grep -vE "^\[|^  " | tail -8; echo "SMOKE2_RC=${PIPESTATUS[0]}"
echo "SMOKE_DONE $(date -u +%FT%TZ)"
