# Round 2 halo exchange probe: six-GPU split result

Record of the measurement that closed the reopen question of the round 2
multirate design (`docs/horizontal-multirate-design-draft-r2.md`, no-go).
The question was whether a 3-ghost halo exchange of the perturbation rows
can be brought to 0.5 ms or less per rank on six GPUs with CUDA-graph
capture and no source change.

## Probe

`tools/lane_b/substep.cpp` at `b7277dfe461bec81b6fbb195e76731ef7d932366`
(branch `sihe/lane-b-step0-gate`, cshsgy/snapy), options
`--bare-exchange true --exchange-split true --probe-samples 30`. Per rank
and per sample it runs the exchange of `hydro_u` (kConserved, interpolating,
the native path) as pack (`begin_exchange`), transfer (`launch_exchange`
and the host wait on its work handles) and unpack (`finalize_exchange`),
each timed between device syncs; then pack and unpack replayed from CUDA
graphs captured on a side stream with the transfer on the host between them.
The eager whole exchange is timed first as the total. Both the split and the
captured split are compared bitwise with the eager exchange from the same
seed; a capture that throws or differs is reported with its reason and no
time. `tools/lane_b/probe_summary.py <dir>` prints the per-rank table.

Command line (six nodes, one GPU each, the round 1 harness layout):

    mpirun --hostfile "$HOSTFILE" -np 6 ... python launch.py --layout six-node \
      --hostfile "$HOSTFILE" --master-addr "$FIRST_HOST" -- \
      build-cu/bin/lane_b_jupiter --deck examples/jupiter_gcm.yaml \
      --checkpoint <developed checkpoint> --method rk3s4 --execution eager \
      --output <dir> --bare-exchange true --exchange-split true \
      --probe-samples 30 --result-role screen-only
    python -I tools/lane_b/probe_summary.py <dir>

## Result (six GPUs, one panel per GPU, nghost 3, 30 exchanges per rank)

Run and reported by Xi in the round 2 thread (2026-12-07, 22:35 UTC);
the per-rank table and the six `rank-N.json` files are to be added here
as-is when they are supplied from the run's output directory.

| quantity, per rank                              | reported range       |
|-------------------------------------------------|----------------------|
| eager whole exchange                            | 1.490 to 1.494 ms    |
| eager pack + transfer + unpack                  | 1.502 to 1.505 ms (+0.6 to +0.9 %) |
| captured pack                                   | 0.03 to 0.06 ms      |
| host transfer                                   | 0.35 to 0.39 ms (slowest rank 0.388 ms) |
| captured unpack                                 | 0.17 to 0.18 ms      |
| captured round (pack + host transfer + unpack)  | 0.588 ms on every rank |

Split and captured split bitwise equal to the eager exchange on every rank.

## Reading

- Decision rule (Xi): slowest-rank host transfer above 0.5 ms means the
  reopen condition cannot be met without a new transport in `src`. It is
  0.388 ms, so the transport is not what blocks the design.
- The captured round, 0.588 ms, is above the 0.5 ms written into the reopen
  condition. With two captured exchanges per substep the probed operator
  costs 1.58 to 2.58 ms per substep against the S = 2 bound of 1.57 ms
  (rho 3.0) and 2.05 ms (rho 3.3); variant B's fast operator does more work
  than the probed one. Round 2 stays closed.
- Reusable regardless of the multirate outcome: capturing pack and unpack
  cuts one 3-ghost halo exchange from 1.49 to 0.59 ms per rank with bitwise
  results. The remaining 0.35 to 0.39 ms per rank is the host-posted
  transfer step (commux posts and waits on the host), the floor of the
  current transport.
