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

## Case 2: `mesh6/`, results `mesh6/mesh_timing.json` (measured 2026-12-21)

- Cubed sphere, shallow water, six panels as six blocks on one process (`mesh6_bp5.yaml`), BP5 float32
  output every cycle, default statistics. Per-cycle wall time (step + output), medians over 150 cycles:
  66.3 ms (event path) against 66.2 ms (synchronize); no NetCDF arm, so this case gives no ratio.

## Proposed limits (for Cheng's decision)

- BP5 file write, synchronous: at most 1.0x the float32 NetCDF write of the same fields.
- SST with its queue on: at most 0.5x on the step thread.
- Measured as the median time on the step thread, same deck, device and block layout for both formats; the
  NetCDF time includes the per-block file and the combine on this process, reported separately; the cubed
  sphere is not yet measured against NetCDF.
