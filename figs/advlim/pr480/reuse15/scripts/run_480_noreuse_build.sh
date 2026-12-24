#!/bin/bash
# #480 reuse-off arm (Xi 1798123505): worktree of 25cf3931 with implicit_hydro.cpp:363 forced to `bool reuse = false;`, CUDA build + pip package. Markers R480NR_*. Not pushed anywhere.
SHA=25cf393161ed04293b9b7a38a080fefe824c6519
W=$WS; Q=$W/aam/advlim470/pr480; S=$W/dev/snapy; T=$W/dev/snapy-480-noreuse
VENV=$W/.venv; KP=$W/aam/r469/pkg_kintera_cu278; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
PFX="$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort"
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$KP/kintera/lib:$NCL CUDA_VISIBLE_DEVICES=0
R=$Q/results/reuse15; L=$Q/logs/reuse15; mkdir -p $R $L
echo "R480NR_START $(date -u +%FT%TZ)"
[ -d $T ] || git -C $S worktree add --detach $T $SHA > $L/worktree.log 2>&1 || { echo R480NR_WORKTREE_FAIL; exit 3; }
echo "R480NR_HEAD $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"
F=$T/src/implicit/implicit_hydro.cpp
n=$(grep -c '^  bool reuse = !retry.defined() && base.defined() && _factored;$' $F); echo "R480NR_LINE_MATCHES $n"; [ "$n" = 1 ] || { echo R480NR_PATCH_FAIL; exit 4; }
sed -i 's/^  bool reuse = !retry.defined() \&\& base.defined() \&\& _factored;$/  bool reuse = false;  \/\/ timing arm only: factor reuse disabled (Xi 1798123505)/' $F
git -C $T diff > $R/noreuse.patch; echo "R480NR_PATCH_LINES $(wc -l < $R/noreuse.patch)"; git -C $T diff --stat
cd $T && cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$PFX" -DPython3_EXECUTABLE=$VENV/bin/python > $L/cfg_cu.log 2>&1; echo "R480NR_CFG_EXIT=$? $(date -u +%FT%TZ)"
ln -sfn build-cu build; nice -n 10 cmake --build $T/build-cu -j 12 > $L/build_cu.log 2>&1; rc=$?; echo "R480NR_BUILD_CU_EXIT=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m5 -E ' error' $L/build_cu.log; exit 1; }
rm -rf build-cu/lib.linux-* build-cu/temp.linux-* $Q/pkg_480_noreuse_cu; $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $Q/pkg_480_noreuse_cu . > $L/pkg_cu.log 2>&1; echo "R480NR_PIP_EXIT=$?"
echo "R480NR_DONE $(date -u +%FT%TZ)"
