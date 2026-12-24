# jihenghu's 340-run tracer scan on CUDA at #488 head b7dc5cd4 (library of 22cce3a9, the same source)

Script, case list and saved CPU reference: jihenghu/snapy branch `tracer-scan-488`, commit `738e36e3a4856e03b5118e3e2ecbea79234c77df`, `figs/tracer_scan_488/tracer_scan.py` (unchanged). snapy = CUDA NETCDF=OFF build of the #488 head, L40S, torch 2.10.0+cu128, kintera 2.7.8, pyharp 2.7.17.

`run_jscan.sh`: the probe `--runs 112,298`, then the full scan as four `--part i/4` processes (`--threads 2`), then `--summarize`. Result: 340 runs, 318 accepted, 22 rejected, 0 other, 0 accepted with a negative tracer; lowest accepted scalar_r +3.0188e-4 (run 298); compared with the saved CPU result at ffd87671: 0 runs with another result, largest change of the lowest scalar_r 1.0e-8 (run 292). CSVs: `probe_cuda.csv`, `scan_cuda_0..3.csv`; per-process logs in `logs/`.
