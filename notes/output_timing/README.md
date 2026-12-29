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

Build and variant: the packaged SST-PR head `94cd758ea33e740609cdf04866fc2acc961c25b9` ("Keep the merged sink's
device synchronize; the StatsLevel 0 case guards it"), the device-synchronize copy variant that merged as #452
(`2354a51fbd6ba2c04baa9327370286418ef2e23d`); `src/output/adios2.cpp` is byte-identical at 94cd758e, 2354a51f and
main 7ddb9ebd, so this is the merged variant and not the discarded event-ordered one. The chain log records
`pkg=94cd758e gpu=NVIDIA L40S`; the chain script, its log and both run logs are in `logs/` (`l5_timing2_chain.sh`,
`l5_timing2_chain.log`, `l5_timing2_netcdf_bp5.log`, `l5_timing2_netcdf_bp5_sst.log`). Buffered writes, as the sinks ship: the BP5 Put is deferred (the tensor is kept
until EndStep), and with one local block the stream's `arrive` calls `end_step` inside the same `write_output_file`
call, so the ADIOS2 buffer is handed to the OS inside the timed region; the NetCDF sink writes through HDF5
(`NC_NETCDF4`, no `NC_SHARE`, no `nc_sync`) and closes the file inside the call. Neither sink forces an fsync; the OS
page cache absorbs both, and the driver changes no engine or library buffering parameter. The results file records
`build_commit`, `copy_variant`, `buffered_writes` and `gpu` per run.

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
