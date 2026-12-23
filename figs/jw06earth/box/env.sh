W=/home/sam/.local/share/slack-agents/ziwei/workspace; KP=$W/aam/pert/pkg_kintera_cu274; HP=$W/aam/w1x/pkg_pyharp_main; NCL=$W/.venv/lib/python3.12/site-packages/netcdf4.libs
export PATH=$W/.venv/bin:/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=$NCL PYTHONPATH=$W/aam/r453/pkg_f12d_cu:$HP:$KP CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
PY=$W/.venv/bin/python; B=$W/aam/jw06trial/box
