#!/bin/bash
# The three resting-column runs (Xi 1797989376/1797990288), sequential, one GPU job at a time.
# N1/N2/N3 and the noise amplitude come from the environment (set from Jiheng's final predictions).
source "$(dirname "$0")/env.sh"
cd /tmp
N1=${N1:-1440}; N2=${N2:-480}; N3=${N3:-1440}; NT=${NT:-1e-7}
echo "RUNS_START $(date -u +%FT%TZ) N1=$N1 N2=$N2 N3=$N3 noise_T=$NT"
$PY $B/run_box.py --out $B/runs/run1 --column $B/a13_day9_column.json --noise-T $NT --max-steps $N1 --dump-every 12 --flush-every 60 > $B/runs/run1.log 2>&1; echo "RUN1_RC=$? $(date -u +%FT%TZ)"
$PY $B/run_box.py --out $B/runs/run2 --column $B/a13_day9_column.json --noise-T $NT --dynamics '{"acoustic-filter": true}' --integration '{"cfl": 1.5}' --max-steps $N2 --dump-every 4 --flush-every 20 > $B/runs/run2.log 2>&1; echo "RUN2_RC=$? $(date -u +%FT%TZ)"
$PY $B/run_box.py --out $B/runs/run3 --column $B/a13_day9_column.json --noise-T $NT --dynamics '{"acoustic-filter": true}' --integration '{"cfl": 1.5}' --force-dt 286.3275 --max-steps $N3 --dump-every 12 --flush-every 60 > $B/runs/run3.log 2>&1; echo "RUN3_RC=$? $(date -u +%FT%TZ)"
echo "RUNS_DONE $(date -u +%FT%TZ)"
