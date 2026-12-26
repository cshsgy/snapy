# Kernel tests of the one-pass limit on the net flux: criteria

Saved before the first run of `limit_kernel.py`. Column kernels only, CPU, FP64. No column solve, no snapy step.

## What is called

- `two.py`: `Mesh2.limit`, the function itself.
- `netflux.py`: `NCol.limit`, the function itself.
- `bench.cpp`: the limit is written inside `main`. The script copies those source lines out of `bench.cpp` unchanged and compiles them in a small frame. So the text is the real one, but the frame is not the timing program.
- **Not part of the kernel:** the update of the cells from the transfers. The script does it, with the formulas of `Mesh2.solve`: content less the divergence of F_n', energy less that of G', momentum plus that of the withheld momentum. Gravity is zero.
- Limit off means the transfers are used as given, as `LIM=0` does.

## Cases and pass criteria

Contents are in units of the layer (transfer divided by layer depth). "Round-off" is 1e-14 absolute, with contents of order 1.

| case | set-up | pass |
|---|---|---|
| a, limit off | closed column of three layers; the middle one holds 0.5 of a gas, 0.3 leaves through each face; outer layers hold 1. Each gas in turn. Once with no explicit transfer and once with one that the limit must add back | middle -0.1, outer +0.3 each, total unchanged, to round-off |
| a, limit on | the same | middle 0, theta 5/6, outer +0.25 each, total unchanged, to round-off |
| b1 | middle holds -0.01, 0.3 asked through each face | both transfers exactly 0, middle still -0.01. `two.py`: `lim_negQ` is 0.01 divided by the density. `netflux.py`, `bench.cpp`: `nlim` goes up by 1 |
| b2 | middle holds -0.01, nothing leaves, 0.005 enters from below | transfers unchanged; `two.py`: `lim_negQ` still flags the cell. `netflux.py` and `bench.cpp` have no counter for short cells; from reading, `nlim` stays 0. Reported, not scored |
| c1 | 500 closed columns of 40 layers, three gases, random transfers, temperatures and speeds | on every face, energy and momentum taken out equal the sum over gases of the withheld mass times the donor cell's `cp T + w^2/2` and `w`, to 1e-13 of the largest |
| c2 | the same columns | column energy and column momentum unchanged to 1e-13 relative to the sum of magnitudes |
| c3 | the same, with the face heat made from the donor cell's state | what is left, G' less sum of F_n' times the donor cell's heat, is 0 to 1e-13 of the largest G |
| d1 | the same columns | sum of F_n' equals F' to 1e-13 of the largest F |
| d2 | the same, but F handed in 5 % larger than the sum of the gases (a total from before a cut) | control: the mismatch comes out as it went in, to 1e-13 of the largest F. This shows that the limit does not repair it |
| e | the same columns | no content that began at or above 0 ends below -1e-14; each gas's total unchanged to 1e-13; the three kernels agree to 1e-13 of the largest transfer |

c1 to e need the limit to act in every random column; the script reports how many. Any miss of a scored line fails the test. Nothing is tuned and no kernel is changed.
