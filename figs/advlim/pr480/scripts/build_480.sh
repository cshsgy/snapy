#!/bin/bash
# #480 CUDA seat: build head 6da3c4f0 CUDA sm_89 (NETCDF=OFF) in dev/snapy-480/build-cu, package pkg_480_cu.
W=$WS; Q=$W/aam/advlim470/pr480; T=$W/dev/snapy-480
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
echo "BUILD480_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD)"
cd $T && cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $Q/logs/cfg_cu.log 2>&1; echo "CFG_CU_EXIT=$?"
nice -n 10 cmake --build $T/build-cu -j 20 > $Q/logs/build_cu.log 2>&1; rc=$?; echo "BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/build_cu.log
mkdir -p $T/build-cu/lib; ln -sfn $NCL/libnetcdf-3622e713.so.22 $T/build-cu/lib/libnetcdf.so; cd $T; ln -sfn build-cu build; rm -rf build-cu/lib.linux-* build-cu/temp.linux-*; rm -rf $Q/pkg_480_cu
$VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_480_cu . > $Q/logs/pkg_cu.log 2>&1; echo "PIP_CU_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_480_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('PKG_480_CU_IMPORT_OK', torch.cuda.is_available())"
echo "BUILD480_DONE $(date -u +%FT%TZ)"
