#!/bin/bash
WS=${WS:?set WS to the workspace root}
# #470 CUDA cost leg: CUDA builds (one at a time) of fix e42170d7, #450 9caccf4f, fix merged onto #450; main = aam/r453/pkg_f12d_cu (tree of 4d51ee23)
W=$WS; E=$W/aam/advlim470; S=$W/dev/snapy
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$HP:$KP LD_LIBRARY_PATH=$NCL CUDA_VISIBLE_DEVICES=
echo "CHAIN470_START $(date -u +%FT%TZ)"
git -C $S fetch -q https://github.com/jihenghu/snapy.git e42170d795fa404c6c2ddf120887423f76e4e820 && echo "FETCH_FIX ok"
git -C $S fetch -q origin refs/pull/450/head:refs/remotes/pr/450 && echo "FETCH_450 $(git -C $S rev-parse refs/remotes/pr/450)"
git -C $S cat-file -t e42170d795fa404c6c2ddf120887423f76e4e820 && git -C $S cat-file -t 9caccf4fa2e7a139af039d00db18bad6493f5c12 || { echo "MISSING_COMMIT"; exit 2; }
mk() { name=$1; sha=$2; T=$W/dev/snapy-$name; [ -d $T ] || git -C $S worktree add -q --detach $T $sha; echo "WT $name $(git -C $T rev-parse HEAD)"; }
mk 470fix e42170d795fa404c6c2ddf120887423f76e4e820
mk 450 9caccf4fa2e7a139af039d00db18bad6493f5c12
T=$W/dev/snapy-470on450; if [ ! -d $T ]; then git -C $S worktree add -q --detach $T 9caccf4fa2e7a139af039d00db18bad6493f5c12; git -C $T -c user.name="Sihe Chen" -c user.email="cshsgy@users.noreply.github.com" merge -q --no-edit e42170d795fa404c6c2ddf120887423f76e4e820 || { echo "MERGE_CONFLICT"; git -C $T merge --abort; exit 3; }; fi
echo "WT 470on450 $(git -C $T rev-parse HEAD) tree $(git -C $T rev-parse HEAD^{tree})"
build() { name=$1; T=$W/dev/snapy-$name; echo "BUILD_START $name $(date -u +%FT%TZ)"
  cmake -S $T -B $T/build-cu -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DUCX=OFF -DNETCDF=OFF -DPNETCDF=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc "-DCMAKE_PREFIX_PATH=$VENV/lib/python3.12/site-packages/torch;$KP/kintera;$HP/pyharp;$VENV/lib/python3.12/site-packages/pydisort" -DPython3_EXECUTABLE=$VENV/bin/python > $E/logs/cfg_$name.log 2>&1; rc=$?; echo "CFG $name exit=$rc"; [ $rc -ne 0 ] && return 1
  nice -n 10 cmake --build $T/build-cu -j 20 > $E/logs/build_$name.log 2>&1; rc=$?; echo "BUILD $name exit=$rc $(date -u +%FT%TZ)"; [ $rc -ne 0 ] && { grep -m3 -E 'error' $E/logs/build_$name.log; return 1; }
  mkdir -p $T/build-cu/lib; ln -sfn $NCL/libnetcdf-3622e713.so.22 $T/build-cu/lib/libnetcdf.so
  cd $T && ln -sfn $T/build-cu build && rm -rf lib.linux-* temp.linux-* build-cu/lib.linux-* build-cu/temp.linux-* && rm -rf $E/pkg_${name}_cu
  $VENV/bin/python -m pip install --no-build-isolation --no-deps --target $E/pkg_${name}_cu . > $E/logs/pip_$name.log 2>&1; rc=$?; echo "PIP $name exit=$rc"
  cd /tmp && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$E/pkg_${name}_cu:$HP:$KP $VENV/bin/python -c "import snapy, torch; print('PKG_${name}_IMPORT_OK', torch.cuda.is_available())"; }
for n in 470fix 450 470on450; do build $n || echo "BUILD_FAILED $n"; done
echo "CHAIN470_BUILDS_DONE $(date -u +%FT%TZ)"
bash $E/run_chain.sh
