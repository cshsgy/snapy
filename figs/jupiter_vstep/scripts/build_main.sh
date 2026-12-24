#!/bin/bash
# CUDA build of snapy main ebd8d2ac (post-#480) in dev/snapy-main-ebd8/build-cu, same flags as the #480 builds; package pkg_main_ebd8_cu. Markers JV_BUILD_*.
W=$WS; Q=$W/aam/jupiter_vstep; T=$W/dev/snapy-main-ebd8; L=$Q/logs
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL
echo "JV_BUILD_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
cd $T && cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $L/cfg_cu.log 2>&1; echo "JV_BUILD_CFG_EXIT=$? $(date -u +%FT%TZ)"
ln -sfn build-cu build; nice -n 10 cmake --build $T/build-cu -j 16 > $L/build_cu.log 2>&1; rc=$?; echo "JV_BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E ' error' $L/build_cu.log; exit 1; }
ln -sfn $NCL/libnetcdf-3622e713.so.22 $T/build-cu/lib/libnetcdf.so
rm -rf build-cu/lib.linux-* build-cu/temp.linux-* $Q/pkg_main_ebd8_cu; $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_main_ebd8_cu . > $L/pkg_cu.log 2>&1; echo "JV_BUILD_PIP_EXIT=$?"
echo "JV_BUILD_DONE $(date -u +%FT%TZ)"
