#!/bin/bash
# #419 block-boundary / flux-reversal checks at 138f74f9 on the existing lane4c packages (no rebuild).
# arms x wind(+10,-10) x nb2(1,2): CPU once, CUDA twice. Then compare_419.py.
W=$WS; E=$W/aam/lane4c; Q=$E/419; T=$W/dev/snapy-l4c; S=$Q/bb_l4.py
VENV=$W/.venv; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$VENV/lib/python3.12/site-packages/netcdf4.libs
export PATH=$VENV/bin:/opt/anaconda3/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL
echo "RUN419_START $(date -u +%FT%TZ) head=$(git -C $T rev-parse HEAD) script_sha256=$(sha256sum $S | cut -c1-16)"
mkdir -p $Q/results $Q/states $Q/logs $Q/decks
run() { # dev pkg arm wind nb2 tag
  local dev=$1 pkg=$2 arm=$3 wind=$4 nb2=$5 tag=$6; local cvd=0; [ $dev = cpu ] && cvd=
  CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$E/$pkg:$HP:$KP $VENV/bin/python $S --snapy $T --arm $arm --device $dev --nb2 $nb2 --wind $wind --steps 100 --deckdir $Q/decks --out $Q/results/$tag.json --state-out $Q/states/$tag.pt > $Q/logs/$tag.log 2>&1
  echo "RUN $tag exit=$? $(grep L4BB_RESULT $Q/logs/$tag.log)"
}
for arm in keyoff64 keyon32 keyon32tr32; do for wind in 10 -10; do for nb2 in 2 1; do
  w=p; [ $wind = -10 ] && w=m; run cpu pkg_l4c_cpu $arm $wind $nb2 ${arm}_${w}_nb${nb2}_cpu
done; done; done
echo "RUN419_CPU_DONE $(date -u +%FT%TZ)"
for r in 1 2; do for arm in keyoff64 keyon32 keyon32tr32; do for wind in 10 -10; do for nb2 in 2 1; do
  w=p; [ $wind = -10 ] && w=m; run cuda pkg_l4c_cu $arm $wind $nb2 ${arm}_${w}_nb${nb2}_cuda_run$r
done; done; done; done
echo "RUN419_CUDA_DONE $(date -u +%FT%TZ)"
$VENV/bin/python $Q/compare_419.py $Q > $Q/results/compare.txt 2>&1; echo "COMPARE_EXIT=$?"; cat $Q/results/compare.txt
echo "RUN419_DONE $(date -u +%FT%TZ)"
