# Carry-over of part 2 to the closure at `bede14e9` (2026-12-25)

Adds to [PART2.md](PART2.md) at `a9122e033beabffd78882fa0acf676d84b555027`, which is unchanged. It answers two points left open there: whether the closure results hold at Sihe's later commit, and whether the closure guard works together with the #454 key.

**Scope: CPU, FP64, one rank, one thread per run.**

| name | commit |
|---|---|
| closure | cshsgy/snapy `bede14e9930a65ac6919b5128e00b9555191436a` (`sihe/r454-part3`), on main |
| closure used in part 2 | cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b`, on the #454 key |
| #454 key | chengcli/snapy `b495250d46ffa780a8ea830daa4243a84991971e` |
| main | chengcli/snapy `5c9370f02d5034fec7521b1c0c0f11aec6ca56de` |

At 23:22 UTC the closure branch had moved to `0cfebadf610f2a9935f5c3938b15389c5ee22676`, two commits later. They change only `notes/454-part3-moving-contact.md`; the code is the same as at `bede14e9`.

## 1. In short

- **The closure results of A and B1c carry over** from `27ee739d` to `bede14e9`, to the extent in section 2.
- **Today's column solve with the closure does not carry over.** It is refused at `bede14e9`, so those columns in PART2.md and the stage notes stay labelled `27ee739d`.
- **The #454 key and the closure guard work together** in a private merge. Each switch alone gives bitwise the results of its own branch, and the two together are refused.

## 2. What carries over

"Bitwise" means equal hashes of the recorded inputs, equal saved states and equal errors at every step. A and B1c are the column models of part 2; neither exists in snapy.

| part 2 result, closure on | compared | result |
|---|---:|---|
| closed column, gate 0, seeds 21-23 | 48 of 48 | peak and last-step error equal in every stored digit; 14 of them also bitwise |
| closed column, gate 0.01, seeds 1-3 | 24 of 24 | equal in every printed digit; 8 of them also bitwise. The gate 0.01 failures carry over as failures |
| moving contact, gate 0, g = 0, -0.001 and -10 | 6 of 6 | bitwise |
| lasting wind, gate 0 | 6, a sample | bitwise. Sizes: [STAGE4, section 4](STAGE4.md#4-lasting-wind) |
| at rest, gate 0, seed 1 | 8 of 48, a sample | growth 1.00000, noise result equal in printed digits |
| today's solve with the closure | none | refused at `bede14e9` |

The explicit scheme itself is also unchanged: 27 of 27 runs (18 closed-column, 9 moving-contact) are bitwise equal at the two commits.

### How the inputs were taken

Part 2 fed A and B1c from a deck with `implicit-scheme: 1`, recording the explicit transfers in the column solve. `bede14e9` refuses that deck, and it does not know the #454 key either. No guard was removed. Instead the deck is explicit (`implicit-scheme: 0`) and the same inputs are recorded one step earlier, in the hydro stage. The A and B1c models are unchanged.

Two checks of this route:
- at `27ee739d` it gives bitwise the same inputs and states as part 2's own route (3 of 3 cases);
- at `bede14e9` the build with recording equals the clean build bitwise (2 of 2 cases).

## 3. The #454 key with the closure guard

`b495250d` was merged into `bede14e9` privately; the merge is not pushed. The only conflict is in `tests/CMakeLists.txt`, where both sides add a test at the same line. Both lines were kept. `src/implicit` is then identical to `b495250d`, and `src/hydro` and `src/recon` to `bede14e9`.

| | check in the merged build | result |
|---|---|---|
| a | `test_vic_counterflow.py`, `test_consistent_temperature.py`, and the C++ test that #454 extends (`test_prescribed_after_sources`) | **pass**; 3 CUDA cases of the C++ test skipped |
| b | key on, closure off, column solve, against `b495250d` | **pass**, 7 of 7 bitwise |
| c | key off, closure on, explicit scheme, against `bede14e9` | **pass**, 7 of 7 bitwise |
| d | key on, closure on, column solve | **pass**, refused with the closure guard's message; the same deck loads with the closure off |
| e | key on, explicit scheme | **refused**, with the closure on or off, by the #454 key's own check |
| f | both off, against main `5c9370f0` | **pass**, 6 of 6 bitwise (2 explicit, 4 column solve) |

Here "bitwise" means the full conserved state, ghost cells included, is equal after every RK stage. The result is the same whether a switch that is off is left out or written as `false`. As a control, switching off the key (b) or the closure (c) changes the result in every case.

**d.** The message is: "[Hydro] dynamics/reconstruct consistent-temperature requires integration/implicit-scheme 0 (explicit vertical step); the closure with the column solve is not yet designed" ([hydro.cpp:54-59](https://github.com/cshsgy/snapy/blob/bede14e9930a65ac6919b5128e00b9555191436a/src/hydro/hydro.cpp#L54-L59)). It appears for the vertical and the horizontal closure key, with gate 0.01 and gate 0, and for `implicit-scheme: 9` (vertical key, gate 0.01).

**e.** The key acts only inside the column solve. Without one there is nothing for it to do, so the deck reader refuses it instead of ignoring it: "integration/vic-cancel-counterflow requires implicit-scheme: 1" ([implicit_hydro.cpp:125-128](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_hydro.cpp#L125-L128)). This happens with `implicit-scheme: 0` and with the setting left out.

**So no deck can have both switches on:** the closure needs the explicit scheme and the key needs the column solve. That is the wanted behaviour until a solve designed for the closure exists.

### Cases

0.65/0.05 for the moving contact (-40 m/s) and the filter case, 0.80/0.05 otherwise; 384 layers of 500 m unless stated.

- **b:** moving contact, g = 0 and -0.001, 20 steps of 1.25 s; at rest with noise, 110 s at g = 0 and -10 (40 steps) and 150 s at g = -10 (20 steps); closed column at 0.1 m/s, 80 steps of 27.5 s; 48 layers by 8 columns with the acoustic filter on, 20 steps of 10 s.
- **c:** 0.3125 s steps. Moving contact, g = 0, -0.001 and -10 with gate 0.01, and g = -10 with gate 0, 80 steps; closed column at 0.1 m/s with both gates, and at rest with gate 0, 1760 steps.
- **f:** explicit: moving contact at g = -0.001 and the closed column. Column solve: the same two, at rest with 110 s steps at g = 0 (3 steps), and the filter case.

## 4. Not tested

CUDA, FP32 with the closure, graph capture, several ranks, cut cells and the full test suite in the merged tree; the lasting-wind and at-rest cases of part 2 outside the samples above; A or B1c inside snapy.
