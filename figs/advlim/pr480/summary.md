# #480 CUDA seat: head 6da3c4f010f3ac762d2070fc83c06e2d144e5d6d (tree 07738809) vs main 8ae4aab065f4142f591dfa2aecb91d94fdc2bb4e, L40S, CUDA sm_89 builds (NETCDF=OFF), kintera 2.7.8

Chain: run_480.sh (logs_run480.log) started 17:15:04Z, done 17:28:38Z. The rest test script runs CPU then CUDA in one process and prints `PASS <device> <case>`; on main the CPU assertion stops the script, so the CUDA part ran in its own process (rest_cuda_only.py). Build: head and main configured and built the same way (build_480.sh, build_main8a.sh).

## 1. The three #470 tests (tests/test_acoustic_filter_rest.py, the head's file on both builds)

| case | head CPU | head CUDA | main CPU | main CUDA (separate process) |
|---|---|---|---|---|
| rest | PASS 0.3068 | PASS 0.3068 | FAIL 3.896e+04 | FAIL 3.896e+04 |
| band | PASS 9.095e-11 | PASS 9.095e-11 | FAIL (retry at step 291)  | FAIL (retry at step 291)  |
| quiet | PASS 9.330e-11 | PASS 9.330e-11 | FAIL 1.156e-08 | FAIL 1.156e-08 |

Limits: rest W(200)/W(20) < 2; band and quiet 2-2.5 cell w < 1e-9 m/s at step 300 / 318. Per-band rates printed by the script on the head:
- band: CPU 2-2.5 cells: 0.183 % per step over 192-300; 2.5-4 cells: 0.108 % per step over 192-300; 4-6 cells: -0.157 % per step over 192-300 | CUDA 2-2.5 cells: 0.183 % per step over 192-300; 2.5-4 cells: 0.108 % per step over 192-300; 4-6 cells: -0.157 % per step over 192-300
- quiet: CPU 2-2.5 cells: 0.177 % per step over 192-318; 2.5-4 cells: -0.017 % per step over 192-318; 4-6 cells: 0.460 % per step over 192-318 | CUDA 2-2.5 cells: 0.177 % per step over 192-318; 2.5-4 cells: -0.016 % per step over 192-318; 4-6 cells: 0.446 % per step over 192-318
The 2-2.5 cell rates are identical on CPU and CUDA; in quiet the two bands at ~1e-13 m/s differ in the third digit between devices (round-off level, no limit applies).

## 2. ctest in the head build-cu (CPU + CUDA variants) and the main build-cu (trace_cloud does not exist on main)

```
CTEST_HEAD exit=0 100% tests passed, 0 tests failed out of 8
1/8 Test #936: test_acoustic_mesh_conservation.release ...................   Passed    4.19 sec
2/8 Test #942: test_acoustic_filter_increment.release ....................   Passed    0.81 sec
3/8 Test #944: test_acoustic_filter_increment_rounding.release ...........   Passed    1.64 sec
4/8 Test #945: test_acoustic_filter_increment_rounding_cuda.release ......   Passed    5.26 sec
5/8 Test #946: test_acoustic_filter_increment_trace_cloud.release ........   Passed    1.56 sec
6/8 Test #947: test_acoustic_filter_increment_trace_cloud_cuda.release ...   Passed    5.09 sec
7/8 Test #948: test_acoustic_filter_increment_trace_donor.release ........   Passed    0.48 sec
8/8 Test #949: test_acoustic_filter_increment_trace_donor_cuda.release ...   Passed    0.81 sec
CTEST_MAIN exit=0 100% tests passed, 0 tests failed out of 5
1/5 Test #936: test_acoustic_mesh_conservation.release ...................   Passed    4.13 sec
2/5 Test #944: test_acoustic_filter_increment_rounding.release ...........   Passed    1.54 sec
3/5 Test #945: test_acoustic_filter_increment_rounding_cuda.release ......   Passed    5.16 sec
4/5 Test #946: test_acoustic_filter_increment_trace_donor.release ........   Passed    0.44 sec
5/5 Test #947: test_acoustic_filter_increment_trace_donor_cuda.release ...   Passed    0.78 sec
```

## 3. Filter-off output head vs main on CUDA (the rest test's mesh + initial state via filteroff_bitwise.py, cfl 0.5, 30 steps, hydro_u after every step; the filter-ON rows are information: the fix changes the filtered stage, so they differ from step 1)

```
RUN fob_n12_off_head exit=0 FOB_RESULT n=12 filter=off cfl=0.5 device=cuda column=False steps=30 redo=0 dt_last=304.475 max|w|=3.255e-09 final_sha=b329fc4b4a2343b4 
RUN fob_n12_off_main exit=0 FOB_RESULT n=12 filter=off cfl=0.5 device=cuda column=False steps=30 redo=0 dt_last=304.475 max|w|=3.255e-09 final_sha=b329fc4b4a2343b4 
BITWISE fob_n12_off_head.pt vs fob_n12_off_main.pt: cfg_same=True steps=30/30 identical first_diff_step=None max_abs_diff=0.000e+00 dt_identical=True final_sha_a=b329fc4b4a23 final_sha_b=b329fc4b4a23
RUN fob_n48_off_head exit=0 FOB_RESULT n=48 filter=off cfl=0.5 device=cuda column=True steps=30 redo=0 dt_last=286.329 max|w|=4.424e-09 final_sha=d10c310550251bb3 
RUN fob_n48_off_main exit=0 FOB_RESULT n=48 filter=off cfl=0.5 device=cuda column=True steps=30 redo=0 dt_last=286.329 max|w|=4.424e-09 final_sha=d10c310550251bb3 
BITWISE fob_n48_off_head.pt vs fob_n48_off_main.pt: cfg_same=True steps=30/30 identical first_diff_step=None max_abs_diff=0.000e+00 dt_identical=True final_sha_a=d10c31055025 final_sha_b=d10c31055025
RUN fob_n12_on_head exit=0 FOB_RESULT n=12 filter=on cfl=1.5 device=cuda column=False steps=30 redo=0 dt_last=913.426 max|w|=1.749e-09 final_sha=0031bf78ce7461e2 
RUN fob_n12_on_main exit=0 FOB_RESULT n=12 filter=on cfl=1.5 device=cuda column=False steps=30 redo=0 dt_last=913.426 max|w|=1.158e-08 final_sha=cbafdb9eb4e70492 
BITWISE fob_n12_on_head.pt vs fob_n12_on_main.pt: cfg_same=True steps=30/30 DIFFERENT first_diff_step=1 max_abs_diff=3.135e-05 dt_identical=False final_sha_a=0031bf78ce74 final_sha_b=cbafdb9eb4e7
RUN fob_n48_on_head exit=0 FOB_RESULT n=48 filter=on cfl=1.5 device=cuda column=True steps=30 redo=0 dt_last=858.988 max|w|=2.933e-09 final_sha=d01e1f1451f934ac 
RUN fob_n48_on_main exit=0 FOB_RESULT n=48 filter=on cfl=1.5 device=cuda column=True steps=30 redo=0 dt_last=858.988 max|w|=1.248e-08 final_sha=0190f8ee217126bf 
BITWISE fob_n48_on_head.pt vs fob_n48_on_main.pt: cfg_same=True steps=30/30 DIFFERENT first_diff_step=1 max_abs_diff=3.211e-05 dt_identical=False final_sha_a=d01e1f1451f9 final_sha_b=0190f8ee2171
```
