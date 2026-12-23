#!/bin/bash
# smoke of the fixed-pressure T noise (Jiheng 1797991010) and of box_bands.py: 24 steps of run 1, dumps every 4
source "$(dirname "$0")/env.sh"; cd /tmp
$PY $B/run_box.py --out $B/smoke/noise_fixed_p --column $B/a13_day9_column.json --noise-T 1e-7 --max-steps 24 --dump-every 4 --flush-every 4 2>&1 | grep -E "^\{|^STEP" | cut -c1-200; echo "SMOKE2_RC=${PIPESTATUS[0]}"
$PY -I $B/box_bands.py $B/smoke/noise_fixed_p_bands.json $B/smoke/noise_fixed_p 2>&1 | tail -9; echo "BANDS_RC=${PIPESTATUS[0]}"
echo "SMOKE2_DONE $(date -u +%FT%TZ)"
