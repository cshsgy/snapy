#!/bin/bash
# Prebuild main 8ae4aab0 (after #450) CPU NETCDF=ON + CUDA sm_89 into dev/snapy-main8a, packages pkg_main8a_{cpu,cu}, for the key-off bitwise base once #479 takes the new main.
W=$WS; Q=$W/aam/lane4c/479; S=$W/dev/snapy
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL
MAIN=8ae4aab065f4142f591dfa2aecb91d94fdc2bb4e; T=$W/dev/snapy-main8a; tag=main8a; mkdir -p $Q/logs
echo "BUILD8A_START $(date -u +%FT%TZ)"
git -C $S fetch -q origin main && { [ -d $T ] || git -C $S worktree add -q --detach $T $MAIN; }
echo "WT $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"
CUDA_VISIBLE_DEVICES= cmake -S $T -B $T/build-cpu -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DUCX=OFF -DNETCDF=ON -DNETCDF_INCLUDES=$W/aam/deps/netcdf/include -DNETCDF_LIBRARIES=$NCL/libnetcdf-3622e713.so.22 "-DCMAKE_PREFIX_PATH=$PFX" "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--copy-dt-needed-entries -Wl,-rpath-link,$NCL" -DPython3_EXECUTABLE=$VENV/bin/python > $Q/logs/cfg_cpu_$tag.log 2>&1; echo "CFG_CPU_${tag}_EXIT=$?"
CUDA_VISIBLE_DEVICES= nice -n 10 cmake --build $T/build-cpu -j 20 > $Q/logs/build_cpu_$tag.log 2>&1; rc=$?; echo "BUILD_CPU_${tag}_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/build_cpu_$tag.log
cd $T; ln -sfn $NCL/libnetcdf-3622e713.so.22 build-cpu/lib/libnetcdf.so; ln -sfn build-cpu build; rm -rf build-cpu/lib.linux-* build-cpu/temp.linux-*; rm -rf $Q/pkg_${tag}_cpu
CUDA_VISIBLE_DEVICES= $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_${tag}_cpu . > $Q/logs/pkg_cpu_$tag.log 2>&1; echo "PIP_CPU_${tag}_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH=$Q/pkg_${tag}_cpu:$HP:$KP $VENV/bin/python -c "import snapy; print('PKG_${tag}_CPU_IMPORT_OK')"
cd $T; cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $Q/logs/cfg_cu_$tag.log 2>&1; echo "CFG_CU_${tag}_EXIT=$?"
nice -n 10 cmake --build $T/build-cu -j 20 > $Q/logs/build_cu_$tag.log 2>&1; rc=$?; echo "BUILD_CU_${tag}_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && grep -m5 -E ' error' $Q/logs/build_cu_$tag.log
mkdir -p $T/build-cu/lib; ln -sfn $NCL/libnetcdf-3622e713.so.22 $T/build-cu/lib/libnetcdf.so; cd $T; ln -sfn build-cu build; rm -rf build-cu/lib.linux-* build-cu/temp.linux-*; rm -rf $Q/pkg_${tag}_cu
$VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_${tag}_cu . > $Q/logs/pkg_cu_$tag.log 2>&1; echo "PIP_CU_${tag}_EXIT=$?"
cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$Q/pkg_${tag}_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('PKG_${tag}_CU_IMPORT_OK', torch.cuda.is_available())"
echo "BUILD8A_DONE $(date -u +%FT%TZ)"
