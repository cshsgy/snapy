#!/bin/bash
# Xi/Jiheng (1798156978/1798157000): the 150/200/300/400 Pa x 5215 s grid runs with the lowest dry density, pressure and tracer read before check_redo, at ffd87671 (pkg_484nc, no tracer check) and at 0071d841 (pkg_484nc3), CUDA. Markers CAUSES_*.
W=$WS; Q=$W/aam/vic484; T=$W/dev/snapy-484; VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
echo "CAUSES_START $(date -u +%FT%TZ)"
for tag in nc:ffd87671 nc3:0071d841; do IFS=: read pkg sha <<< "$tag"; cd /tmp && PYTHONPATH=$Q/pkg_484$pkg:$KP:$HP python $Q/scan_causes.py --device cuda --tests $T/tests --out $Q/scan_causes_$sha.txt > $Q/logs/scan_causes_$sha.log 2>&1; echo "CAUSES_RUN $sha rc=$? $(grep -c REJECTED $Q/scan_causes_$sha.txt) rejected of $(grep -c CAUSE $Q/scan_causes_$sha.txt)"; done
echo "CAUSES_DONE $(date -u +%FT%TZ)"
