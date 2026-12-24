#!/bin/bash
# Jiheng's 340-run tracer scan (jihenghu/snapy tracer-scan-488 738e36e3, figs/tracer_scan_488/tracer_scan.py) on CUDA at the round-4 head (pkg_484h = 22cce3a9 code): first --runs 112,298, then the full scan in four parts, then --summarize. Markers JSCAN_*.
W=$WS; Q=$W/aam/vic484; T=$W/dev/snapy-484; VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs; J=$Q/jiheng_scan
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$Q/pkg_484h:$KP:$HP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
mkdir -p $Q/jscan_out && cd $Q/jscan_out; echo "JSCAN_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
python $J/tracer_scan.py --device cuda --tests $T/tests --runs 112,298 --out $Q/jscan_out/probe_cuda.csv > $Q/logs/jscan_probe.log 2>&1; echo "JSCAN_PROBE rc=$?"; tail -5 $Q/logs/jscan_probe.log | cut -c1-200 | sed 's/^/JSCAN_PROBE_LINE /'
for i in 0 1 2 3; do python $J/tracer_scan.py --device cuda --tests $T/tests --part $i/4 --threads 2 --out $Q/jscan_out/scan_cuda_$i.csv > $Q/logs/jscan_part$i.log 2>&1 & done; wait
for i in 0 1 2 3; do echo "JSCAN_PART $i $(tail -1 $Q/logs/jscan_part$i.log | cut -c1-160)"; done
python $J/tracer_scan.py --summarize $Q/jscan_out/scan_cuda_0.csv $Q/jscan_out/scan_cuda_1.csv $Q/jscan_out/scan_cuda_2.csv $Q/jscan_out/scan_cuda_3.csv > $Q/logs/jscan_summary.log 2>&1; echo "JSCAN_SUMMARY rc=$?"; cat $Q/logs/jscan_summary.log | cut -c1-220 | sed 's/^/JSCAN_SUM /'
echo "JSCAN_DONE $(date -u +%FT%TZ)"
