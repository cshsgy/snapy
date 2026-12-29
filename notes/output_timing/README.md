# Lane 5 write-cost timing (CANOE-109, Q3)

Measurements behind the lane 5 write-cost proposal (#428 thread, 2026-12-28). Nothing here is a test; the
scripts are the drivers that produced the numbers, kept so that other lanes can time the same case.

## Case 1: `l5_timing.py`, results `l5_timing_results.json` (measured 2026-12-21 at the #452 head)

- Deck: `examples/straka.yaml` scaled 16x to 1024 x 4096 cells, one block, CUDA (L40S), eager execution;
  `SNAPY_EXAMPLES` names the examples folder.
- Arms, one output block per arm, every model step calls `make_outputs`: `netcdf` (float32, per-block file
  plus the combine on this process), `bp5` (`type: adios2`, engine BP5, float32, synchronous), `sst`
  (engine SST, float32, no reader attached, RendezvousReaderCount 0, QueueLimit 3, Discard).
- 10 warm-up outputs, then 50 timed; each output call and each model step is bracketed by
  `torch.cuda.synchronize()`; medians over the 50. Payload 80 MiB per step (five float32 fields).
- Medians: step 149.5 ms; output netcdf 274.6 ms, bp5 113.4 ms, sst 71.6 ms (0.41x and 0.26x of netcdf).
- Two sink variants were timed on 2026-12-21 at the #452 head, both on the L40S with the same deck and protocol:
  `l5_timing_results.json` is the event-ordered copy variant (19:47 UTC; step medians netcdf 149.47, bp5 149.60,
  sst 149.61 ms), and `l5_timing_results_sync.json` is the device-synchronize variant that merged (19:54 UTC;
  bp5 step 149.61 ms, output 119.6 ms = 0.44x; sst step 149.66 ms, output 68.1 ms = 0.25x). The #452 PR table and
  the lane 5 note ("SST step time 149.7 ms against BP5 149.6 ms") quote the synchronize run, rounded; the
  margins below quote the event-ordered run. Both are inside the limits.

## Case 2: `mesh6/`, results `mesh6/mesh_timing.json` (measured 2026-12-21)

- Cubed sphere, shallow water, six panels as six blocks on one process (`mesh6_bp5.yaml`), BP5 float32
  output every cycle, default statistics. Per-cycle wall time (step + output), medians over 150 cycles:
  66.3 ms (event path) against 66.2 ms (synchronize); no NetCDF arm, so this case gives no ratio.

## Limits (ruled) and margins

- CANOE-109 (Q3) was ruled by Cheng on 2026-12-13 for lane 5 (output thread, 1797123689.976519 and the
  following parts; full text reposted 2026-12-29, output thread 1798581358.736779): (1) a synchronous write of a
  new format may cost the step loop at most 1.5x the float32 NetCDF write of the same fields in the same run;
  (3) SST with no reader attached stays within 5 % of the BP5 step time, its queue memory (QueueLimit x step
  payload) stated in the PR and not gated; (2) is lane 4's queue limit (queue at depth 2: at most half of that
  NetCDF write on the step thread, no blocked push at the deck's cadence). Measured on the Straka x16 case above,
  medians over 50 output steps after 10 warm-up, with buffered writes and torch.cuda.synchronize() around the
  timing (ruling text: output thread 1797123690.490649). #441 and #452 report against these limits.
- Measured margins at the #452 head: BP5 0.41x of NetCDF (limit 1.5x); SST step time 149.6 ms against BP5
  149.6 ms, within 5 % (the SST output call is 19 % below BP5's; step plus output 15-19 % below). Both inside
  the ruled limits.
- Measured as the median time on the step thread, same deck, device and block layout for both formats; the
  NetCDF time in `l5_timing_results.json` is one number per step that includes the per-block file and the
  combine on this process (one block here); the combine is not timed separately; the cubed sphere is not yet measured against NetCDF.
- CANOE-109 sets the same measurement and limits for lanes 3, 4 and 5: (1) for every new format's synchronous
  write, (2) for lane 4's queue, (3) for SST; each lane reports its numbers in its PR body. Lane 6 reports the same
  measurement and gets its limit when its first numbers exist (Cheng, output thread 1798581358.736779).

## Case 1b: `l5_timing2.py`, results `l5_timing2_results.json` (measured 2026-12-29, same-run form)

CANOE-109 (1) compares a new format's write with "the float32 NetCDF write of the same fields in the same run". Case 1
timed one output block per run; this case writes the streams in ONE run of the same deck (Straka x16, 1024 x 4096, one
block, CUDA L40S, eager), every stream due at every step, and times each stream's write separately on the step thread:
the writes go through the binding's `OutputType.write_output_file` (`block.cpp_module.get_outputs()`), with the
schedule advanced by hand exactly as `MeshBlockImpl::make_outputs` does (`next_time += dt`, `file_number += 1`), each
write bracketed by `torch.cuda.synchronize()`; 10 warm-up steps, then medians over 50.

Build and variant (corrected 2026-12-29 22:30 UTC; the first statement here named the merged variant and was wrong):
the run loaded the package `aam/output/pkg_sst`, dist-info `snapy-3.2.5.dev2+gd089d4bf.d20261221`, built 2026-12-21
19:33 UTC from an uncommitted tree on top of #441's merge d089d4bf. Its `libsnap_release.so` (sha256 d5f246d0...,
7091360 bytes) imports `cudaStreamWaitEvent` and `cudaEventCreateWithFlags` and not `torch::cuda::synchronize`, so it is
the event-ordered device-copy variant: the code committed as 7dd7ff41 ("Order the ADIOS2 device copy after torch's
stream with an event") and replaced by the synchronize form in 94cd758e (the #452 head, merged as 2354a51f). The same
package produced the 2026-12-21 event-ordered run in `l5_timing_results.json`. The chain log's `pkg=94cd758e` was `git
rev-parse` of the source checkout, not of the package, and is misleading. The merged synchronize variant is the package
`pkg_sst_sync` (dist-info `snapy-3.2.5.dev5+g763207ac.d20261221`, built 19:53 UTC; `libsnap_release.so` sha256
8d730459... imports `torch::cuda::synchronize`), which produced `l5_timing_results_sync.json`. The two packages share
the Python extension and `libsnap_cuda_release.so` byte for byte, and `src/output/adios2.cpp` differs between 7dd7ff41
and 94cd758e only in the device-copy ordering (33 lines), so the deferred Put and `end_step` path, and the buffering
statement below, are the same in both. The 0.35x below is therefore the event-ordered variant's same-run ratio; the
merged variant's same-run ratio is measured separately with `pkg_sst_sync` (see "Case 1b, merged variant" below).
The chain script, its log and both run logs are in `logs/` (`l5_timing2_chain.sh`, `l5_timing2_chain.log`,
`l5_timing2_netcdf_bp5.log`, `l5_timing2_netcdf_bp5_sst.log`). Buffered writes, as the sinks ship: the BP5 Put is deferred (the tensor is kept
until EndStep), and with one local block the stream's `arrive` calls `end_step` inside the same `write_output_file`
call, so the ADIOS2 buffer is handed to the OS inside the timed region; the NetCDF sink writes through HDF5
(`NC_NETCDF4`, no `NC_SHARE`, no `nc_sync`) and closes the file inside the call. Neither sink forces an fsync; the OS
page cache absorbs both, and the driver changes no engine or library buffering parameter. The results file records
`package_dist`, `libsnap_release_sha256`, `build_commit`, `copy_variant`, `buffered_writes` and `gpu` per run.

Where the files went: `MeshBlockOptionsImpl::from_yaml` takes `basename` from the deck file's stem and does not read
`output_dir` (default `.`), so a run from a temporary deck writes `tmp<random>.out0.<step>.nc` and `tmp<random>.out1.bp`
into the process cwd, and the chain's `--out` directory stayed empty (`FILES_*=0 4.0K` in the chain log). The 12-29
streams landed in the `dev/snapy-sst` checkout the chain started in, were checked there (61 files per NetCDF stream, 61
steps per BP5 stream, 4.8 GiB per BP5 stream) and deleted the same day. The rerun chain below starts in a scratch
directory instead.

Each stream holds 61 steps: the untimed write at t0, then 10 warm-up and 50 timed steps
(checked on a 4-write run: NetCDF frames at t = 0, 0.1, 0.2, 0.3 and `bpls` on the BP5 stream `time 4*scalar = 0 0.1
0.2 0.3`; the 4.8 GiB per BP5 stream of the x16 run is 61 x 83.9 MB). The step itself does not change.

- `netcdf+bp5`: step 149.6 ms; netcdf write 323.7 ms (min 222.3, max 374.0);
  bp5 write 113.3 ms (min 109.2, max 124.8) = 0.35x netcdf (limit 1.5x).
- `netcdf+bp5+sst` (SST as a third stream, no reader, for information only): step 149.5 ms; netcdf 316.4 ms
  (min 218.1, max 377.6); bp5 112.2 ms (min 109.3, max 140.8) = 0.35x;
  sst 70.4 ms (min 20.4, max 94.6) = 0.22x.
- Against case 1: BP5 is unchanged (113 ms in both forms); the NetCDF write is slower in the same run (323.7 ms
  against 274.6 ms alone) with a wide spread, so the same-run ratio (0.35x) is below the three-run ratio (0.41x).
  A plausible cause is that the two streams share one NVMe filesystem, but nothing in this run isolates that, so it
  is a hypothesis, not a measured cause. Both ratios are inside the 1.5x limit (113.3 / 274.6 = 0.41x even against
  the NetCDF-only write). CANOE-109 (3) (SST step time within 5 % of the BP5
  step time) remains the two-run comparison of case 1; a third stream in one run cannot measure it.

## Case 1b, merged variant: `l5_timing2_sync_results.json` (measured 2026-12-29 22:27 UTC, same-run form)

The same driver and deck, run with the merged device-synchronize package `pkg_sst_sync` (dist-info
`snapy-3.2.5.dev5+g763207ac.d20261221`, `libsnap_release.so` sha256 8d730459..., which imports `torch::cuda::synchronize`;
the chain log records these three facts from the package itself, not from a checkout). Process cwd is a scratch directory,
so the deck-stem output files landed there (63 and 64 entries, 9.6 GB per run) and were removed by the chain. Chain
script, chain log and run logs: `logs/l5_timing2_sync_chain.sh`, `logs/l5_timing2_sync_chain.log`,
`logs/l5_timing2_sync_netcdf_bp5.log`, `logs/l5_timing2_sync_netcdf_bp5_sst.log`. GPU0 L40S, otherwise idle.

- `netcdf+bp5`: step 149.6 ms; netcdf write 317.2 ms (min 217.5, max 410.4);
  bp5 write 113.3 ms (min 111.2, max 134.5) = 0.36x netcdf (limit 1.5x).
- `netcdf+bp5+sst` (SST as a third stream, no reader, for information only): step 149.5 ms; netcdf 338.5 ms
  (min 244.6, max 390.7); bp5 112.3 ms (min 64.3, max 132.2) = 0.33x; sst 91.0 ms (min 15.4, max 106.0) = 0.27x.
- The BP5 write median is the same as the event-ordered package's (113.3 ms in both two-stream runs), so the copy
  ordering does not show in this measurement; the 12-21 single-run difference (113.4 against 119.6 ms) is most
  plausibly run-to-run spread, a hypothesis this run does not test (the two 12-21 runs were separate processes seven
  minutes apart). Lane 5's same-run number for the merged code is 0.36x (two streams) and 0.33x (three streams), inside 1.5x.
