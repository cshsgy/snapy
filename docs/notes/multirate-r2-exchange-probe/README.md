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

Run and reported by Xi in the round 2 thread (2026-12-07, 22:35 UTC).
Per-rank table as posted (times in ms, 30 exchanges per rank, nghost 3,
one block per rank):

```
rank | eager | split pack | split transfer | split unpack | split sum (vs eager) | capt pack | host transfer | capt unpack | capt round | max|diff| split/capt
0    | 1.494 | 0.173 | 0.637 | 0.694 | 1.503 (+0.66%) | 0.027 | 0.388 | 0.174 | 0.588 | 0/0
1    | 1.490 | 0.291 | 0.428 | 0.785 | 1.504 (+0.94%) | 0.049 | 0.362 | 0.178 | 0.588 | 0/0
2    | 1.493 | 0.280 | 0.391 | 0.834 | 1.505 (+0.82%) | 0.050 | 0.362 | 0.176 | 0.588 | 0/0
3    | 1.494 | 0.318 | 0.411 | 0.773 | 1.502 (+0.57%) | 0.061 | 0.348 | 0.180 | 0.589 | 0/0
4    | 1.493 | 0.302 | 0.351 | 0.851 | 1.504 (+0.74%) | 0.048 | 0.362 | 0.178 | 0.588 | 0/0
5    | 1.493 | 0.315 | 0.442 | 0.746 | 1.503 (+0.70%) | 0.060 | 0.350 | 0.178 | 0.588 | 0/0
```

The raw `rank-N.json` files are kept in the run record, not on this branch.
The eager split transfer on rank 0 (0.637 ms) is long because rank 0 packs
fastest and waits for its neighbours; each transfer stopwatch includes that
wait. The whole-exchange capture was off for this run.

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
