# #454 study, part 2: a column solve that moves species and heat with the net flux

This is the one text for part 2. It replaces the four stage notes as the thing to read; they stay as the record: [NOTE](NOTE.md) (stage 1), [STAGE2](STAGE2.md), [STAGE3](STAGE3.md), [STAGE4](STAGE4.md). Where stages disagree, the later one is used and section 10 says so.

> **Changed on 2026-12-26: A uses the old face rule, PROVISIONALLY.** Xi has accepted it as the provisional choice (Slack event Ev0D09P71UGJ); **the final choice is Cheng's, after the note due on 01-07.** On faces where the net flux reverses, or where there is almost no explicit flux, the old rule takes the **donor cell's** values. Xi had first asked for reconstructed values there; the old rule does not give them. It also misses some of the limits set for a face rule. All its known misses are in one place: [section 2, "The old rule"](#the-old-rule-provisional-and-its-known-misses). **The old rule alone is not shown to fix [#496](https://github.com/chengcli/snapy/issues/496), which stays open** (section 2, "Open item"). Every A and B1c result below is for the old rule, without the limit on the net flux, unless it says otherwise.

> **Required settings for design A: the closure on, at gate 0, and the limit on the net flux on.** The scripts here default to **no limit**. Set **`LIM=1`** to turn it on (`D_LIM=1` in `rule_k/wind_rules.py`). The closure is a setting of each run, not of `RULE`.

> **Rule K is withdrawn.** Versions of this file from `3ebe3f587d7534c788f71eb0987160950b5fbadb` to `a3a8ee4b5c612a94611080d1b3bfb947db5dcbcc` gave it as the rule for A. On a face that keeps the explicit flux's heat, K takes the heat from after snapy's explicit species limiter but the species from before it. Where that limiter has cut a gas, the two no longer belong together, and the peak temperature error of a whole run reaches 58.5 K, against about 2 K with the old rule (section 6). The sizes 0.0071 K and 0.0012 K given for the heat left by the limit are withdrawn with it. **Rules B and P were tested as replacements and are not chosen.**

> **What Sihe has checked:** this file and its scripts with the old rule as the provisional choice, at `25cdfe4a3833ee80b4541f5a660c2aaa94b1d749` ([section 12 of Sihe's note](https://github.com/cshsgy/snapy/blob/a6ae03a94223f6eb724683e6b9e2d9cadb39f626/notes/454-part2-check.md?plain=1#L79), cshsgy/snapy `a6ae03a94223f6eb724683e6b9e2d9cadb39f626`): agreed, with F6 closed as a stated miss. That was by reading and one rerun of `rule_k/tables_dl.py` on the records, without column runs. **Follow-up at `766000ce96bc8d8e121c0565c2ad3de735b07243`** ([section 12a](https://github.com/cshsgy/snapy/blob/281e37919901de6ca4c4217c4befaccbe97833c0/notes/454-part2-check.md?plain=1#L105), cshsgy/snapy `281e37919901de6ca4c4217c4befaccbe97833c0`): F8 and F9 are closed. Sihe reran the kernel tests of the limit with the same results, and agrees with the build requirement, the condition on F6 and the short-cell counter. The heat record in `rule_k/leftover_heat/` was read, not recomputed. **Not checked by Sihe:** the other source files outside this repository, beyond their checksums; B1c with the limit; clouds, several blocks, scheme 9, CUDA, FP32 and snapy itself; Tianhao's cloud masses. **Later edits are not checked yet:** the wording on #496 and the left-out run (section 2), the lasting wind of the explicit scheme (section 6), and H8, L9 and the test order (section 8).

**Read this first**
- **All results for A and B1c come from a private CPU column model.** Neither exists in snapy.
- "Today" is snapy's own column solve at `b495250d46ffa780a8ea830daa4243a84991971e` (head of #454), with the #454 key on unless stated.
- "The closure" is Sihe's `consistent-temperature` at cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b`. The closure results apply to that commit only. A sample carries over to `bede14e9930a65ac6919b5128e00b9555191436a`, see [CARRYOVER-2026-12-25.md](CARRYOVER-2026-12-25.md).
- "Gate" is the closure's speed limit, `consistent-temperature-umin`. "Peak" is the largest |T - 348 K| over all steps, "last" the value at the last step, both in the 32 layers around the contact.
- **Old rule (D):** the donor cell's value on those faces, the explicit flux's own elsewhere. In the scripts `RULE=D`, the default. The design also has the limit on the net flux: `LIM=1`, off by default so that the older results repeat. Rules K, B and P are defined in section 2.
- 0.80/0.05 means water-vapour mass fraction 0.80 below and 0.05 above. Gravity is in m/s2. FP64, H2/He/H2O, 348 K, 500 m layers.
- Labels: **[proved]**, **[computed]** (sampled cases), **[measured]** (snapy itself or a timer), **[read]** (from code), **[hypothesis]**, **[not measured]**.

## 1. Recommendation

1. **Build A, the net-flux solve. Keep B1c as the fallback.** It is a close call.
2. **Put A in together with Sihe's closure, and only with it.** This replaces my earlier advice "before it or with it". The closure with today's solve fails (section 6). A without the closure is not good enough in a lasting wind ([STAGE4, section 4](STAGE4.md#4-lasting-wind)).
3. **Use gate 0 with A.** With the closure's default of 0.01 m/s, A and B1c fail some slow-wind cases.
4. **Face values: the old rule, provisional; the final choice is Cheng's. A limit on the net flux goes with it** (section 2). The limit is a safeguard, but a required part of the design: with the old rule a gas fell short without it only over dry gas, with 8 columns and the filter, and then by at most 1.4e-11 of the density.
5. **Know its main limitation:** a sharp, strong composition contact that crosses much of a layer in one step. There the peak errors are 8.5 and 11.0 K (section 6).
6. Next step: a snapy build on CPU, tested as in section 8. **Cheng decides.**

**Why A before B1c** (old rule for both)

| | A | B1c |
|---|---|---|
| proof at zero gravity | yes (section 3) | none |
| filter on, -10, 1e-4 K perturbation | stable in 12 of 12 | stable in 11, one marginal |
| moving contact with the closure, peak | 0.19-0.22 K | 0.13-0.15 K |
| drift with the closure, gate 0, peak | at most 0.0031 K | at most 0.014 K |
| code | new assembly | one matrix entry, plus face values and net transfer |
| one solve | 19 us | 29 us [estimate]; today 23 us. First timing, most likely on a busy machine; for quiet timings see section 7 |

**What would overturn it:** A growing in a snapy build of T1 or T2; A failing with real clamps, clouds or CUDA where B1c does not; a need for the full matrix (`implicit-scheme: 9`) that A cannot meet; a proof for B1c.

## 2. The solve

### Equations

One velocity w carries mass, every gas n and the heat (y_n = rho_n/rho, k = R/cv of the mixture):

```
d_t rho_n + d_z(rho_n w)       = 0
d_t (rho w) + d_z(rho w^2 + p) = rho g
d_t E + d_z(rho w H)           = rho w g          H = sum_n y_n cp_n T + w^2/2

dp = k (dE - w dm + w^2/2 drho) + T sum_n (R_n - k cv_n) drho_n
                                  ^ pressure response to composition; missing in the code today
```

One Runge-Kutta stage. L and R are the cells below and above a face, h the implicit step, Z = rho c, `A` the mass the explicit flux moved, `d` the donor cell:

```
face velocity   S  = S_A + dS,  S_A = A/(h rho_d(A)),  dS = (Z_L dv_L + Z_R dv_R + dp_L - dp_R)/(Z_L + Z_R)
face pressure   dP = (Z_R dp_L + Z_L dp_R + Z_L Z_R (dv_L - dv_R))/(Z_L + Z_R)
net transfer    F  = h rho_d S                    donor below if S > 0, above if S < 0
species, heat   F_n = y_n,f F,   G = H_f F

drho_n,i = -(F_n,up - F_n,lo)/dz
dm_i     = M_i - (h/dz)(dP_up - dP_lo) + h g drho_i
dE_i     = -(G_up - G_lo)/dz + g (F_up + F_lo)/2 + W_i[drho]
dv_i     = (dm_i - v_i drho_i)/rho_i
```

`M_i` is the explicit momentum increment, `W` the code's corrected potential-energy work. A mean flow adds `h S_A drho_d` to F and `v_d dF + A dv_d` to the momentum flux. Solve, take the sign of S, and repeat if a donor changed. The full derivation is in [NOTE, section 2](NOTE.md#2-the-proposed-solve).

- **Unknowns:** (drho, dm, dp), so 3x3 blocks for any number of species. [computed: `band.py`]
- **B1c** keeps today's matrix and changes one entry: the face pressure uses the velocity jump, `c rho^ (dm_L/rho_L - dm_R/rho_R)/2`, not the momentum jump. It forms F, F_n and G as A does under the old rule. The limit has not been put into it.
- **The #454 key has nothing left to do** in A or B1c: each face has one transfer, so no opposing pair can arise. [proved]

### Wall rows

- **Reflecting wall:** S = 0, so F = F_n = G = 0. The wall pressure change is `dp - Z dv` at the bottom and `dp + Z dv` at the top.
- **Driver-filled through-flow ends:** the explicit end flux is kept and no implicit transfer is added. The implicit change of H2, He and H2O sums to zero over the column to 4e-16 of what is exchanged. [computed: STAGE4]
- Ends that let sound out are not derived.

### Face values from the closure

1. The closure sets the face density `rho_f = p_f/(R(y_f) T_f)`. The Riemann solver turns the faces into explicit transfers of mass A, species A_n and energy G_A. The closure's formula does not change.
2. **Where F keeps A's direction and A is not almost zero:** the explicit flux's own species and heat, `y_n,f = A_n/A` and `H_f = G_A/A`. Both are read after snapy's explicit species limiter, so they belong together.
3. **Where F reverses, or where the explicit flux is almost zero** (`|A| <= 1e-10 h (Z_L + Z_R)`): the composition and enthalpy of the net flux's donor *cell*. Where F reverses, the explicit part is also re-expressed with that cell's density.
4. Z and the donor density in `F = h rho_d S` stay cell values.
5. The gate is 0.

This is the **old rule**, `RULE=D`, the rule of all four stages.

### The old rule: provisional, and its known misses

**Status: provisional.** It uses donor-cell values on reversed and near-zero faces, not the reconstructed values Xi first asked for. Xi accepts it with two conditions (Slack event Ev0D09P71UGJ):

1. It stays provisional and its failures are stated. The final choice is Cheng's, after the note due on 01-07. B and P are kept with their numbers as tested alternatives (the tables below and section 6).
2. A face rule that passes both the species limits and Tianhao's Jupiter cloud case is an open item, and #496 is not called fixed before one exists ("Open item" below).

**The other rules tested**

| rule | species | heat | status |
|---|---|---|---|
| **old rule (D)** | explicit flux's own; donor cell on reversed and near-zero faces | the same | **provisional** |
| K | reconstructed on every face | explicit flux's own; reconstructed on reversed and near-zero faces | **withdrawn**: heat and species do not match, 58.5 K |
| B | reconstructed on every face | the same | tested, not chosen |
| P | explicit flux's own; reconstructed on reversed and near-zero faces | the same | tested, not chosen |

**What the old rule misses.** Limits 1 to 5 were written for rule P ([criteria_p.md](rule_k/criteria_p.md)) and are read here for the old rule. Limit 6 came later. The old rule is itself the reference of limit 6 and part of the reference of limit 1, so it cannot miss those two. The runs have the closure on and the limit on the net flux, with one exception: the 144 starts of the growth row were run without the limit. With it, 48 of them were repeated and are the same to the last bit, and 24 more starts over dry gas give at most 1.000006. On the smooth profiles the limit never acts, and all 240 runs of A are the same with and without it, to the last bit.

| limit | old rule |
|---|---|
| 1. peak in the four layer runs | is part of the reference; cannot miss |
| 2. heat left by the limit, bound under 0.1 K per solve and per run | met in the 39 limit cases. **Missed in 4 of the later moving contacts**: bound at most **5.63 K**, measured at most **2.3 K** (below) |
| 3. contacts at rest, moving, drifting: at most 1e-9 K above K's | **missed as written**: the last error is above K's by more than 1e-9 K in **24 of 51** contacts, all 24 of the drift cases, by at most 2.3e-7 K. The peak is never above it by more than 1.2e-13 K. **The 51 leave out 16 strong-noise runs,** where the old rule's last error is up to **2.1e-4 K** above K's |
| 4. growth, closure on, no more than K's | met: at most 1.000007 per step |
| 5. conservation to 1e-13; no gas below -1e-14 of the density | met: 5.1e-15; lowest -3.2e-16 |
| 6. new extremes of a gas, at most 0.1 % of its jump beyond the old rule's | **is the reference**; cannot miss. Its own extremes are below |
| **S2**, smooth profiles, gate 0: order at most 0.5 below A without the closure | **failed**: 11 misses, all in density, 1 pair not resolved |
| **S3**, error at most 1.1 times that without the closure | **failed**: 24 misses, density up to 69 times. Against today's solve it passes, largest ratio 0.66 |
| **S4**, error at most 1.1 times that at gate 0.01 | **failed**: 8 misses, all at 0.005 m/s |

S2 to S4 are from the [gate 0 test](https://github.com/jihenghu/snapy/blob/976f10af5bddff72af72983d7ad758aa8bd7b9d0/notes/454-gate0-smooth-cost/README.md) at `976f10af5bddff72af72983d7ad758aa8bd7b9d0`. Its limits were mine and were not agreed with Sihe and Xinyue beforehand. The failures are for A with the closure at gate 0. They were found without the limit on the net flux. **With it the score is the same, miss for miss, and the test stays NOT PASSED,** because the limit acts in none of the 240 runs of A (80 each with the closure at gate 0, at gate 0.01 and off), nor in 30 more with gravity, which are reported and not scored ([criteria_dl.md](rule_k/criteria_dl.md), saved before those runs). Whether another face rule would change the failures was not tested.

**Limit 2: bound and measured size are two things.** The four misses are contacts moved at +40 m/s, step 11.25 s, 5 steps. [computed]

| contact, gravity | bound, one solve / whole run | measured, largest in one solve |
|---|---:|---:|
| 0.95/0.05, -10 | **5.63** / 3.69 K | -2.17 K |
| 0.95/0.05, 0 | 4.72 / 3.41 K | **-2.32 K** |
| 0.80/0, -10 | 0.136 / 0.095 K | -0.124 K |
| 0.80/0.05, -10 | 0.103 / 0.073 K | -0.094 K |

- "Measured" is the temperature with the limit as it is, less the temperature if the withheld gas took the flux's heat with it. Over a whole run the largest is 2.3 K, and 1.5 K in the case with the 5.63 K bound.
- **The measured size depends on how the heat is split between the gases.** The explicit flux has only a total heat, and its pressure work belongs to no gas. The values above use one common temperature. With each gas at its own reconstructed face temperature the largest is 1.0 K, and the sign changes in three of the four cases.
- **The bound is not proven under every split,** because its condition leaves out the pressure work. At 0.95/0.05, zero gravity, 2 of 19 faces have parts of mixed sign, and there it does not hold at all. No measured value was above its bound.
- Most of the error in the two 0.95/0.05 cases is something else: their peak errors are 8.5 and 11.0 K against a fine-step explicit run. The main cause is the large-step error of the net-flux solve (section 6, "A known limitation").
- **A variant that gives the withheld gas the flux's heat is not adopted.** It lowers the peak error in one of the four cases (by 1.44 K), raises it in three (by 0.05 to 0.08 K), and still misses limit 2.

**Limit 6 is judged by stage:** at any time within a step, for each gas and each sign, in % of that gas's own jump at the contact. The explicit limiter cut a gas in 38 of 124 cases; only those count. Values at the end of a step are given beside it and do not decide. [computed]

| beyond the old rule | B | P |
|---|---:|---:|
| **any time in the step (decides)** | **missed in 13 of 38, up to 4.71 %** | **missed in 4 of 38, up to 5.40 %** |
| after the first and second Runge-Kutta average | 12 above 0.1 %, up to 3.32 % | 4 above, up to 2.85 % |
| at the end of a step, on this wording | none above, at most 0.0048 % | none above, at most 0.0016 % |

- **Two scales, same verdicts.** The table uses Sihe's wording: each gas and sign apart, in % of that gas's own jump. On the scale first saved (all gases in % of the water jump, with a range of its own for the layer runs) B misses **14** and P **4**. The one extra case is the windy thin layer at 110 s. **That nothing is above 0.1 % at the end of a step holds only on Sihe's wording.** Step-end values of the windy thin layer:

| case | B, saved scale | B, Sihe's wording | P, saved scale | P, Sihe's wording |
|---|---:|---:|---:|---:|
| `em:20:110` | **+0.131 %** | +0.0009 % | +0.018 % | +0.0016 % |
| `em:20:27.5` | -0.008 % | +0.0005 % | +0.001 % | +0.0001 % |

  The +0.131 % is the only value above 0.1 %. Earlier figures of +0.037 % for B at 110 s, and -1.903 % (B) and -0.772 % (P) at 27.5 s, are withdrawn: they compared different ranges.
- **The old rule adds extremes too.** Largest value beyond the starting range in any of the 124 cases, in % of that gas's jump:

| | **old rule** | B | P |
|---|---:|---:|---:|
| any time in a step | **6.0** | 10.1 | 11.0 |
| after the first and second Runge-Kutta average | 2.31 | 4.25 | 5.07 |
| at the end of a step | **0.58** | 0.024 | 0.57 |

- All of these but B's step-end value are helium or water in contacts moved at +40 m/s, step 11.25 s. At the end of a step the old rule's extremes are larger than B's. So being the reference of limit 6 does not mean that the old rule adds none.
- **Records:** [the 38 cases on the scale first saved](rule_k/limit6/limit6-cut-cases-corrected.md), [all cases by stage, gas and sign](rule_k/limit6/limit6-cuts-and-signs.md) and the [CSV](rule_k/limit6/limit6-signed-all-cases.csv) behind it. The measured heat and the variant that is not adopted: [report](rule_k/leftover_heat/one-pass-heat-measured.md) and [its rule, saved before the runs](rule_k/leftover_heat/RULE-heat-variant.md).

**Without the closure** the old rule is the better one, but not good enough: [computed]

- **Growth**, filter on: 1.0003 per step, temporary growth at most 6.57, none above 10. K, B and P: 1.0002, but 17.2, with 8 of 12 cases above 10. Filter off: 2.77 against 4.48 (section 3).
- **Lasting wind, closure off:** it still fails there ([STAGE4, section 4](STAGE4.md#4-lasting-wind)). K, B and P are higher than the old rule, by up to 73 K.
- **Lasting wind, closure on, gate 0:** all 27 runs are valid and at most 0.1 K, for every rule. B is at most 0.0005 K above the old rule, P is the same (section 6).

**Open item: a rule that passes both the species limits and Tianhao's Jupiter cloud case.** [#496](https://github.com/chengcli/snapy/issues/496): in a moist Jupiter case the cloud mass grows with the time step. **The old rule alone is not shown to fix #496. It stays open until a rule is shown to pass both.**

- *Reported by Tianhao in [#496](https://github.com/chengcli/snapy/issues/496), not rerun by me.* The runs are of main `5c9370f02d5034fec7521b1c0c0f11aec6ca56de` and of Tianhao's test build on it, not of design A. The test build moves only the species with the net flux and leaves heat unchanged. All runs: scheme 9, FP32, HLLC, limiter and redo on. Mean cloud mass over hours 96 to 144:

| species carried by | filter, CFL | cloud mass, 1e16 kg |
|---|---|---:|
| main | #480's filter, 1.5 | 13.54 |
| net flux, reconstructed value on its upwind side, every face | #480's filter, 1.5 | 7.75 |
| net flux, reconstructed value on its upwind side, every face | none, 0.15 | 7.79 |
| net flux, **donor cell's value on every face** | #480's filter, 1.5 | 19.7 |

- **None of these is the old rule.** It uses the donor cell on reversed and near-zero faces only, and the explicit flux's own values elsewhere. The 19.7 is the donor cell everywhere.
- One further run, reported outside #496, is left out until its author agrees to public quoting. It is not a run of the old rule.
- **Design A has no Jupiter result.** That case runs with scheme 9 and FP32, which A does not have.
- A pass threshold for the cloud mass is not agreed.
- If another rule is needed, it would only change the reversed and near-zero faces. Where the flux keeps its direction, the explicit flux's own species and heat would stay. **No such rule is designed.** P is one form of it, and it misses limits 1, 2 and 6.

### Why rule K is withdrawn [read, computed]

- **What happens.** snapy's explicit limiter scales each gas's flux separately and takes the withheld gas's heat out of the energy flux with it ([`flux_positivity.cpp:104-156`](https://github.com/cshsgy/snapy/blob/27ee739dab9da0d711c320705b80c9af6f6faf0b/src/hydro/flux_positivity.cpp#L104-L156)). The solve reads A, A_n and G_A *after* that cut. Rule K then used `H_f = G_A/A`, which no longer contains the cut gas, with the reconstructed `y_n,f`, which still does. The transfer moves the wrong heat for its gas, by `F sum_n (A_n/A - y_n,f)(cp_n T_f + w_f^2/2)`.
- **The two worst faces**, first step, 110 s:

| | thin layer, +-20 m/s wind | over-pressured layer |
|---|---:|---:|
| water in rule K's species / in the explicit flux | 1.16 % / 1e-8 | 1.19 % / 1e-20 |
| heat beyond that of the donor cell's state, E | -100149 J/m2 | 2922 J/m2 |
| of which from the mismatch | -100486 J/m2 (100.3 %) | 2671 J/m2 (91 %) |
| water's share of E, with the flux's own species | **-18.2 %** | **-16.5 %** |

- **It is not caused by the limit on the net flux.** That limit only takes out gas with its donor cell's heat.
- **The old rule does not have it,** because it takes both from the explicit flux on these faces. Nor do B, which takes both from the reconstruction on every face, and P.
- The reason for K had been that the solve returns the explicit flux exactly when it adds nothing. The old rule does that too, also where a gas was cut.

### The limit on the net flux

After the donor sides have settled, for each cell i and gas n:

```
Q     = max(0, u_n + explicit increment without the vertical transfer)      what the cell holds
O     = (max(F_n,up, 0) + max(-F_n,lo, 0))/dz                               what it sends out through both faces
theta = min(1, Q/O)
F_n'  = theta(donor cell) F_n,   withheld  w_n = F_n - F_n'
F'    = F - sum_n w_n
G'    = G - sum_n w_n (cp_n T + w^2/2)(donor)      momentum transfer: less sum_n w_n w(donor)
```

- Both cells at a face use the same limited transfer, so conservation is kept. One pass; the matrix is not solved again.
- **Heat left by the limit (F6): closed as a stated miss** ([Sihe's note, line 87](https://github.com/cshsgy/snapy/blob/a6ae03a94223f6eb724683e6b9e2d9cadb39f626/notes/454-part2-check.md?plain=1#L87)). The transfer carries the face's enthalpy, but the withheld share is taken out with the donor cell's. What is left over is `sum_n w_n [cp_n (T_f - T_d) + (w_f^2 - w_d^2)/2]`, with f the face state and d the donor cell. Energy is still conserved, because both cells use the same G'. Under the old rule: [read]
  - **On reversed and near-zero faces it is exactly zero:** the face state is the donor cell. The kernel test finds 1.8e-16 of the largest transfer (section 8, K6). This needs the donor sides to have settled. When the search for them ends in a cycle, a face can hold the state of the other cell. That was counted on 2 faces in the 39 limit cases; whether the limit acted there was not recorded.
  - **It arises only on faces that keep the explicit flux's direction and heat.** There only the total heat is known, and its pressure work belongs to no gas. So **no exact form per gas exists**, and the formula above is a reading, not a value.
  - **Limit 2 stays missed** in the 4 strong contacts of the table above.
- snapy's own explicit limiter also takes the withheld gas out with the donor cell's heat.
- **Withdrawn: the sizes 0.0071 K per solve and 0.0012 K per run** given here before. They were measured with rule K, against one common temperature computed from the face's heat and rule K's species, so the measure had K's error built in. `rule_k/leftover.py` and `leftover.jsonl` stay as the record of what was run.
- **A bound instead.** E is the heat of a face beyond that of the donor cell's state. If the parts of E that belong to the gases all have one sign, the heat left by the limit is at most `max_n(w_n/F_n) |E|`, because `w_n/F_n = 1 - theta_n` lies between 0 and 1. **With mixed signs there is no bound.** Largest over the first 39 limit cases, both faces of a cell added: [computed]

| rule, limit on | one solve | summed over a run |
|---|---:|---:|
| **old rule** | 0.0016 K | 0.0010 K |
| K (withdrawn) | 3.90 K | 0.65 K |
| P | 0.0016 K | 0.0010 K |
| B (no free split; the heat itself) | 0.0012 K | 0.0002 K |

- **Later cases give much more:** contacts moved at 40 m/s have bounds up to 5.63 K with the old rule, 3.17 K with P and 2.19 K with B. Measured sizes for the old rule are in the subsection above.
- **Mixed signs do occur,** for any rule that keeps the explicit flux's heat, because a face can be warmer but slower than the donor cell, and heat capacity and speed then pull different gases different ways. It was seen on 191 of 4788955 such faces with P, by at most 1.6e-4 K, and on 2 of 19 faces in one moving contact with the old rule.
- **Not covered:** the pressure work in the explicit energy flux, which belongs to the mixture; clouds; several blocks; and snapy itself.
- **F must follow the gases.** Keeping F and giving the withheld share to the other gases can empty the cell of those.
- **Requirement for a snapy build: form A from the gas fluxes after the explicit limiter's cut,** `A = IDN row + all ICY rows`, and not from a total made before it. Otherwise the gases no longer sum to F'. The limit does not repair this: a 5 % mismatch put in comes out as it went in (section 8, K7). The place matters. `flux_positivity_carry_` takes out only the heat and momentum; the gas rows are cut right after it, by `reg.scale` in the same function, `PositivityLimiter::post_` ([`flux_positivity.cpp:257-281`](https://github.com/chengcli/snapy/blob/5c9370f02d5034fec7521b1c0c0f11aec6ca56de/src/hydro/flux_positivity.cpp#L257-L281)). So read A, A_n and G_A after the whole of `PositivityLimiter::apply`. [read]
- **One pass is enough if the cell is not already short before the vertical transfer.** The outflow is then at most Q, and inflow only adds. If the cell is already short, nothing leaves it, but it stays short unless inflow fills it. This was seen with the filter under K, down to -1.7e-13 of the density before the transfer; no cell ended short there.
- The limit does nothing against new extrema above zero, and it does not replace snapy's explicit limiter for the horizontal fluxes.
- **How much the old rule needs it:** little. Without it the lowest value over dry gas in one column is -5e-19 of the density. With 8 columns and the filter it is -1.4e-11 after a stage, in the worst of 4 runs, and nothing is short at the end of a step. With the limit it is -3.2e-16. **It is not free:** in the windy thin layer at 110 s the peak error is 2.08 K with it and 1.91 K without. At 27.5 s it makes no more than 0.01 K. [computed]

### What holds exactly [proved, for the discrete form with closed ends]

Mass, each species, and energy plus potential energy are conserved. Species transfers sum to the mass transfer. This does not depend on the face value or on the limit. **Without the limit positivity is not guaranteed.** With it no gas is taken below zero, under the condition above.

## 3. Linear stability

**Growth** is the long-run factor per step of a small perturbation of a contact at rest. Unstable means above 1.02. "Transient" is the largest temporary growth; above 10 a case is called marginal.

### Proved

For A at zero gravity, uniform T and p, any composition jump, donor-cell reconstruction and small perturbations, the acoustic energy cannot grow over a full RK3 step, at any step or layer depth. The step factor is `R(z) = (z^3 + 23 z^2 + 66 z + 72)/(6 (z+1)(z+4)(2z+3))` with |R| <= 1 for Re z >= 0 ([NOTE, section 5](NOTE.md#5-what-is-proved-about-the-net-flux-solve)). The proof does not cover gravity, WENO5, the filter or the closure.

**Does it carry over to A with the limit?**

- **The proof is for the old rule without the limit.** Rule K gives the same step in the proof's setting, because with donor-cell reconstruction the face states *are* the two cells.
- **The limit: only while it does not act.** For a small enough disturbance theta is 1 in every cell that holds the gas it sends out. **No proof covers a step in which the limit acts.**
- **For A as used, the evidence is the column tests only:** WENO5, gravity, the filter, the closure and an acting limit are all outside the proof.

### The four face rules [computed]

Growth with 12 starts per case, 0.65, 0.80 and 0.90 over 0.05, 110 to 250 s, g = -10 unless stated. Largest growth per step (largest transient):

| set | cases | **old rule** | K (withdrawn), B and P |
|---|---:|---:|---:|
| **closure on**, filter on, 1e-4 K | 12 | **1.000007 (1.040)** | 1.000007 (1.042) |
| **closure on**, filter off, 1e-3 K | 12 | **1.0000 (1.013)** | 1.0000 (1.013) |
| closure off, filter on, 1e-4 K | 12 | 1.0003 (**6.57**) | 1.0002 (**17.2**), 8 marginal |
| closure off, filter off, 1e-3 K, g = 0 and -10 | 24 | 1.0000 (2.77) | 1.0000 (4.48) |

- **Closure on: nothing separates the rules.** Nothing grows.
- **Closure off: the old rule has the smaller transient,** and no case above 10. K, B and P agree with each other to 2e-6 relative, start by start. They take the reconstructed heat on reversed and near-zero faces, and without the closure the reconstructed face temperature at the contact is 114 to 202 K off.
- K, B and P were compared by a rule saved first ([criteria_pb.md](rule_k/criteria_pb.md)): growth above the larger of K's and the old rule's by more than 0.001. No case is flagged.
- **With the limit:** 48 starts over 0.05 gas (0.65 and 0.90, 110 and 250 s, closure and filter on) are the same to the last bit with it on and off, because it never acts. 24 starts over dry gas, 0.80, 110 and 250 s, where the limit acts, give growth at most 1.000006 and transient at most 1.022 with the old rule.

### Filter off, single column, old rule [computed]

0.65, 0.80 and 0.90 over 0.05; g = 0 and -10; 110, 150, 200 and 250 s: 24 cases each.

| scheme | largest growth | unstable | marginal |
|---|---:|---:|---:|
| today, key off | 10724 | 24 | 0 |
| today, key on | 50.4 | 17 | 7 |
| energy change inside the solve | 2.30 | 8 | 0 |
| pressure change inside the solve | 21.1 | 6 | 18 |
| **A** | 1.0000 | **0** | **0** |
| **B1c** | 1.0000 | **0** | **0** |

Sources: `results.csv` for all but B1c; `results2.txt`, "filter off", for B1c. That block has A too, with the same verdicts.

### Filter on, 8 columns, g = -10, old rule [computed]

Growth, with the transient in brackets. A and B1c at 1e-4 K, today's solve at 1e-3 K.

| contact | step | today, key on | A | B1c |
|---|---:|---:|---:|---:|
| 0.65/0.05 | 110-250 s | 1.000-1.002 | at most 1.0003 (3.8) | at most 1.0007 (5.1) |
| 0.80/0.05 | 110 s | 1.006 | 1.0002 (4.5) | 1.0008 (8.7) |
| 0.80/0.05 | 150 s | **2.103** | 1.0001 (3.4) | 1.0004 (8.0) |
| 0.80/0.05 | 200 s | **1.198** | 1.0000 (3.4) | 1.0008 (4.9) |
| 0.80/0.05 | 250 s | **2.283** | 1.0000 (3.4) | 1.0007 (4.6) |
| 0.90/0.05 | 110 s | **2.636** | 1.0001 (6.6) | 1.0008 (11.8), marginal |
| 0.90/0.05 | 150 s | **1.075** | 1.0000 (6.5) | 1.0003 (8.2) |
| 0.90/0.05 | 200 s | **3.404** | 1.0000 (6.5) | 1.0008 (7.5) |
| 0.90/0.05 | 250 s | **44.4** | 1.0000 (6.4) | 1.0007 (7.1) |

- Today's column is the largest of 12 starts, structured ones included. Random starts give less, for example 1.62 at 0.80/0.05, 250 s (section 4).
- Forty nonlinear steps from 5e-5 m/s noise: peak at most 6.2e-4 K (A) and 7.3e-4 K (B1c); today up to 161 K.
- At -1e-6, standing in for zero gravity: no growth above 1.001, but 8 of 12 cases are marginal for each. Run at 1e-3 K only.

### Where the validation missed its targets

- **V1, model step against snapy, target 1e-6 of the change:** met at 1e-4 K (2e-7 to 5e-7), **missed at 1e-3 K** (2e-6 to 5e-6) and at 1e-2 K (1e-5 to 5e-5). The filter-on claims therefore rest on the 1e-4 K runs. There is no measurement in snapy at 1e-4 K.
- **V3, a 10 times smaller perturbation should change growth by at most 1 %:** met at 110 and 150 s, **missed at 200 s** (-2 to -4 %) **and 250 s** (-25 %).
- **V2, today's growth within 5 % of the measured value:** met at all four steps.
- **The stage-1 single-column analysis failed against filter-on growth:** +24 % at 200 s and +41 % at 250 s. It is used for the filter-off table only. The 8-column analysis replaces it with the filter on.

## 4. Growth in today's solve: the open questions

0.80/0.05 at rest, g = -10, filter on, #454 key in the first solve only or in both. [measured, in snapy] Nine seeds.

| step | first solve only | both solves |
|---|---:|---:|
| **250 s** | **1.61-1.63** | **2.12-2.22** |
| 200 s | 1.086-1.123 | 1.225-1.293 |
| 150 s | 2.02-2.09 | 2.02-2.09 |

- **250 s is the clearest evidence for the first solve only.** The ranges are far apart.
- **200 s also points that way, with more scatter.** One batch, whose start differed by round-off, had a "both" run as low as 1.151. The 25 % rule still holds in that batch: the three-seed means are 1.101 and 1.232, so the growth above 1 is 2.3 times larger with both. Even the lowest "both" run against the highest "first only" run of any seed gives 1.23 times.
- **150 s shows no difference.**
- **Growth is not monotonic in the step.** First solve only:

| step | 110 s | 150 s | 200 s | 250 s |
|---|---:|---:|---:|---:|
| growth | 1.006 | 2.0 | 1.1 | 1.6 |

  **The cause is unknown.** Smoothing the implicit transfer's donor switch leaves the growing steps in place, so that switch is not the cause. The key's own switch and the explicit upwinding were not tested. [hypothesis: one of them sets the windows]
- **The key does not stabilise the contact.** At 150 to 250 s it cuts growth from 1613-4893 per step to about 1.1-2.1.
- **At 0.90/0.05, 110 s, full gravity** growth stays near 2.5 with the filter or without: 2.57-2.61 and 2.50-2.52 (8 columns).
- **Heat with the filter on** (joint-test column, 10 s steps): the largest temperature difference from the filter-off run peaks early at **0.37 K**. The 0.21 K quoted before is the later plateau.
- **First only against both where a clamp acts: not measured.** No clamp acted in any of these runs.

A and B1c do not show this growth in the model, so the question matters only if today's solve stays.

Sources: [supplement](https://github.com/jihenghu/snapy/blob/bd3f3642f9accdcb74ad44bb1086b8acd67d2d95/notes/second_solve_key_150_250/SUPPLEMENT.md) and its `results.csv`; [both-solves note](https://github.com/jihenghu/snapy/blob/505bec34f320ea5054cf157d2916cf268da6cbc1/notes/454-second-solve-key-heat-stability.md); STAGE2, section 5.

## 5. Tiny gravity is not zero gravity

Today's solve, at rest, 110 s, key on, filter off, single column. [measured]

| | 0.80/0.05 | 0.90/0.05 |
|---|---:|---:|
| g = 0 | 1.473 | 5.219 |
| g = -1e-6 | 1.000 | 1.000 |
| g = -1e-6, density reference off | up to 1.50 | 8.50 |

- Any nonzero gravity switches on the balanced vertical reconstruction ([`hydro_forward.cpp:612-627`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro_forward.cpp#L612-L627)). Its density reference is what stops the growth at 110 s.
- It does not stop it at every step: 0.90/0.05 at 200 s and -1e-6 grows 2.01 per step (`results2.txt`, section 3).
- #494 gives the same 1.50 and 8.50 at -0.001 with the density reference off.
- So a run at -1e-6 cannot stand in for one at zero.

**Moving contact**, 0.65/0.05, -40 m/s, 25 s, 1.25 s steps, peak. [measured]

| g | key on | key off | main `5c9370f02d5034fec7521b1c0c0f11aec6ca56de` |
|---|---:|---:|---:|
| 0 | 9.83 K | 8.96 K | 8.955 K |
| -0.001 | 94.3 K | 94.4 K | 94.374 K |
| -0.001, density reference off | 9.87 K | 8.98 K | not run |

The jump to 94 K is on main and is separate from #454; it is [#494](https://github.com/chengcli/snapy/issues/494). That face density and face composition then describe different gases, so that the face *temperature* is wrong, was a **[hypothesis]** when #494 was opened. Stage 3 recorded face temperatures of 186 and 478 K in a slow 0.1 m/s wind, not in this case. For the -40 m/s case it remains a hypothesis.

**This constrains the fix.** The density reference causes the 94 K error, but it also holds the contact at rest. With a consistent face density at -10, today's solve grows 1.45 to 477 per step (0.80 and 0.90, 110 and 200 s, filter off). A and B1c stay at 1.0000. [computed]

## 6. Results with the closure

**These runs use the closure at `27ee739dab9da0d711c320705b80c9af6f6faf0b`.** On 2026-12-25 a sample was repeated at `bede14e9930a65ac6919b5128e00b9555191436a` with the same results for A and B1c ([CARRYOVER-2026-12-25.md](CARRYOVER-2026-12-25.md)). **A and B1c have the old rule except where another rule is named.**

### The limit on the net flux in whole runs [computed]

Closure on, gate 0. Lowest mass fraction after any stage, relative to the density. K is shown because it is the case in which the limit was needed.

| case | old rule, no limit | **old rule, limit** | K, no limit | K, limit |
|---|---:|---:|---:|---:|
| 0.80 over **dry** gas, +-5 m/s noise, 6 runs | -5e-19 | -5e-19 | -3.4e-9 | -6.7e-20 |
| nearly empty layer (1e-8 vapour), 5 % over-pressure, 2 runs | 9.5e-9 | 9.5e-9 | -6.2e-4 | -6.5e-21 |
| 8 columns with the filter, dry gas, 4 runs | **-1.4e-11** | -3.2e-16 | -4.7e-8 | -3.2e-16 |

- Conservation of each gas and of energy with the old rule: at most 5.1e-15 relative.
- **Over 0.05 gas the limit changes nothing with the old rule:** moving, resting and drifting contacts and the noise runs give the same errors with it on and off, to the last bit, in all runs compared.
- **What was chosen after seeing results:** the dry-gas case was added after the first strong-noise runs. The windy thin layer, fixed in advance as the harder case, had nothing going short; the over-pressured layer replaced it. The old rule's 8-column runs without the limit were added on 2026-12-26.
- **Side iteration:** 1 to 3 passes. A few solves under +-5 m/s noise cycled and stopped with one face unsettled.
- **In the lasting wind** the limit never acts, in 81 runs each of P, B and K. Nor does it with the old rule: 81 contact and 72 uniform-gas control runs of A, with it and without, agree in every recorded field. The verdicts are therefore those without the limit:
  - control: 72 of 72 pass;
  - gate 0: all 27 runs valid and at most 0.1 K. Against today's better result 6 of the 9 wind and step groups pass and the 3 at 110 s are **undecided**, because today's solve has no valid run there. Against A with the closure off 6 pass and the 3 at 0.005 m/s are **undecided**;
  - gate 0.01: the 9 runs at 0.005 m/s are **invalid**, the other 18 valid and at most 0.1 K;
  - closure off: none of the 27 is within 0.1 K, and the 9 at 0.005 m/s are invalid.
- **B1c** has the old rule and no limit.

### The face rules in whole runs [computed]

Limit and closure on, gate 0, 384 layers, 2200 s. Temperature error in K, peak / last, in the 32 layers around the contact. The layer holds 1e-8 vapour in 0.05 gas, 8 layers above the 0.80/0.05 contact. **The old rule is the provisional choice; B and P are tested and not chosen; K is withdrawn.**

| layer | step | **old rule** | B | P | K (withdrawn) |
|---|---:|---:|---:|---:|---:|
| thin, +-20 m/s wind | 110 s | **2.077 / 0.292** | 2.000 / 0.212 | 2.307 / 0.427 | 58.504 / 29.778 |
| thin, +-20 m/s wind | 27.5 s | **2.460 / 0.094** | 2.532 / 0.184 | 2.460 / 0.103 | 34.593 / 4.903 |
| over-pressured | 110 s | **5.004 / 5.004** | 5.036 / 5.036 | 5.004 / 5.004 | 5.120 / 5.120 |
| over-pressured | 27.5 s | **4.998 / 4.995** | 5.029 / 5.027 | 4.998 / 4.995 | 5.116 / 5.113 |

| limit | **old rule** | B | P |
|---|---|---|---|
| 1. peak in the four layer runs at most 0.1 K above the worse of B and the old rule | reference | reference; against the old rule alone at most +0.07 K | **missed** in one: +0.23 K |
| 2. bound on the heat left by the limit under 0.1 K | met in 39 cases, **missed** in 4 later ones, 5.63 K | met in 39, **missed** in 8 later ones, 2.19 K | met in 39, **missed** in 4 later ones, 3.17 K |
| 3. 51 contacts at most 1e-9 K above K's | **missed** in 24, by at most 2.3e-7 K; 16 strong-noise runs left out (up to 2.1e-4 K) | **missed** in 10, by at most 3.7e-4 K; in the 16 left out up to 2.7e-3 K | met |
| 4. growth, closure on, no more than K's | met | met | met |
| 5. conservation 1e-13; no gas below -1e-14 of the density | met | met | met |
| 6. new extremes, by stage | reference | **missed** in 13 of 38 | **missed** in 4 of 38 |

- **No rule meets all six as written.** Limits 1 to 5 were fixed before P's first run ([criteria_p.md](rule_k/criteria_p.md)), limit 6 before the runs that test it. That stages decide was in the saved text and was confirmed after the results were known.
- **K's 58.5 K was already in the records and was not reported here at first.** The windy case had been set aside because nothing ran short in it.
- **Where P's miss of limit 1 comes from:** the reversed faces. A run that uses reconstructed values only on reversed faces repeats P. A run that uses them only on near-zero faces repeats the old rule. *Hypothesis, not tested:* on such faces P moves the reconstructed, uncut species, while its neighbouring faces move the species cut by the explicit limiter.
- **Changing only one half of the pair does not help:** with P's species but the old rule's heat the peak is 5.51 K, and with P's heat but the old rule's species 6.49 K (110 s). These are diagnoses (`rule_k/cause_p.py`), not proposed rules.
- **8 columns with the filter over dry gas, 250 s, seed 2:** K 0.594, the other three 0.394 K.
- **Moving contacts, 0.65/0.05, -40 m/s: B is better than the old rule here.** Last error, K:

| g | **old rule**, P and K | B |
|---|---:|---:|
| 0 | 0.0969 | 0.0935 |
| -0.001 | 0.119 | 0.0918 |
| -10 | 0.124 | 0.0984 |

- **Strong noise, 16 runs:** the old rule's last error is at most 0.0153 K, B's at most 0.0090 K. Which is lower follows the seed.
- **Not run for any rule:** clouds, several blocks, scheme 9, CUDA, FP32 and snapy. Smooth profiles and timing: the old rule only, with K timed once.

Scripts and records: `python rule_k/tables_d.py` prints the old rule's figures, `tables_p.py` this part, and `tables_pb.py` the next two parts and the table of section 3, all from the saved records.

**Where the limit acts** in the 39 limit cases. "Acts" means it scales a transfer at all; the second number counts only shares above 1e-14 of the donor cell's density. Over dry gas most of the action is round-off. [computed]

| | **old rule** | B | P | K (withdrawn) |
|---|---:|---:|---:|---:|
| all: runs, of 39 | 23 / 16 | 38 / 28 | 37 / 24 | 38 / 28 |
| all: solves, of 23988 (old rule 23994) | 9470 / 169 | 23311 / 11777 | 20780 / 4768 | 23310 / 11777 |
| all: faces, of 9.03 million | 53402 / 237 | 205280 / 27286 | 135198 / 9232 | 205403 / 27284 |
| windy thin layer, 2 runs: solves, of 300 | 2 / 2 | 4 / 4 | 2 / 2 | 3 / 3 |
| over-pressured layer, 2 runs: solves, of 300 | 0 / 0 | 28 / 28 | 1 / 1 | 28 / 28 |
| noise, one column, 7 runs: solves, of 960 | 115 / 0 | 899 / 15 | 187 / 5 | 899 / 15 |
| 8 columns, filter, 4 runs: solves, of 960 | 786 / 67 | 960 / 592 | 888 / 191 | 960 / 592 |
| growth starts, filter, 24 runs: solves, of 21468 (old rule 21474) | 8567 / 100 | 21420 / 11138 | 19702 / 4569 | 21420 / 11139 |

- **The old rule needs the limit least.** B and K need it most, and almost equally often: the reconstructed species on faces that keep their direction have not been cut by the explicit limiter. No cell ended short in the one-column runs under any rule.

### A known limitation: strong contacts at large steps [computed]

**The peak errors of 8.5 K (g = -10) and 11.0 K (g = 0) are a limitation of design A, not of one face rule.** Case: 0.95/0.05, +40 m/s, 5 steps of 11.25 s, so the contact crosses 0.9 of a layer per step. Closure and limit on; error against an explicit run with a step of 0.3125 s, largest of the five step ends within 32 layers of the contact. The plan and the test for a main cause (less than half the error left in **both** cases) were saved before the runs.

**Main cause: the large-step error of the net-flux solve. D, P and B share it.**

| run, peak error in K | g = -10 | g = 0 |
|---|---:|---:|
| **old rule (D)** | **8.52** | **10.98** |
| P | 9.65 | 8.71 |
| B | 16.29 | 16.88 |
| D, nothing withheld by either limiter | 12.67 | 12.20 |
| D, half the step | 3.44 | 3.24 |
| D, a third of the step | 1.35 | 1.78 |
| D, 20 m/s at the full step | 3.34 | 3.19 |
| *added later:* D, density term off | 4.49 | 4.18 |
| *added later:* D, density term and limit off | 1.60 | 2.06 |

- **It is there before any limiter or reversed face matters.** At g = 0 the explicit part alone keeps 348 K in the first solve, and the full solve makes 8.6 K.
- **Not the cause alone:** snapy's explicit limiter, the limit on the net flux, the donor-cell values on reversed faces. The reference is ruled out.
- So these errors give no reason to prefer P or B.
- **It follows how much of a layer the contact crosses in a step,** not the acoustic step alone.

**Open item, not a design change: the density term.** The solve lets the mass flux follow the donor cell's density at the end of the solve (`h S_A drho_d` in section 2), while the face's composition and heat stay at their old values. Switching this term off is the largest part found, but alone it misses the saved test: **53 % of the error is left in the 8.5 K case and 38 % in the 11.0 K case.** This test was added after the first results. *Hypothesis, from reading the code:* the flux then no longer carries the matching volume of gas, and the compression changes the temperature. Growth and accuracy elsewhere with the term off are **not tested**.

**Scope:** two cases, one contrast, upward wind, 384 layers and one grid, FP64, in the column model. Not covered: other contrasts, downward wind, a finer grid, clouds, methane, the filter, several blocks, CUDA and snapy itself. The remaining 1.6 and 2.1 K are not explained. Records: [report](rule_k/peak_error/peak-error-cause.md), [plan](rule_k/peak_error/PLAN-peak-error-cause.md), [addendum for the density term](rule_k/peak_error/ADDENDUM-density-term.md).

### The face rules in the lasting wind [computed]

Set-up of STAGE4, 81 runs of A for each rule: closure off, gate 0.01 and gate 0; three winds, three steps, three seeds. A run is flagged if its peak or last error is above the larger of K's and the old rule's by more than 0.1 K. The old rule repeats its 81 records exactly. Verdicts and differences only; sizes are in [STAGE4, section 4](STAGE4.md#4-lasting-wind).

| closure | K and old rule differ in | flags, valid runs | flags, invalid runs | against the old rule, valid runs |
|---|---:|---:|---:|---|
| on, gate 0 | 4 of 27, by at most 4e-6 K | none | - | P the same; B at most 0.0005 K higher |
| on, gate 0.01 | 15 of 27 | none | B 3, P 1 | P the same; B at most 0.0005 K higher |
| off | 27 of 27 | none | none | P, B and K all higher, by up to 73 K |

- **At gate 0, the setting for A, all 27 runs of each rule are valid and at most 0.1 K.** This case does not separate the rules.
- **The four flags** are at 0.005 m/s behind a gate of 0.01: B by 0.13, 0.57 and 1.6 K, P by 1.5 K. Every rule's runs there are invalid by the existing rule, the old rule's included, because a face or two crosses the gate. They are no evidence for or against any rule.
- **Closure off:** at 110 s, and in part at 44 s, P, B and K runs also become invalid where the old rule's are valid.

### Contacts at rest under each face rule [computed]

Does the rule for faces with almost no explicit flux matter at rest? 0.80 and 0.90 over 0.05, 110 and 200 s, g = -10, 48 layers, closure on, gate 0, noise of 5e-5 m/s, 40 steps, six seeds: 24 runs for each rule, three solves per step.

| | **old rule** | species only | B | K | K with the limit |
|---|---:|---:|---:|---:|---:|
| jump face has almost no explicit flux, of 2880 solves | 2568 | 2568 | 2568 | 2568 | 2568 |
| jump face reversed, of 2880 solves | 146 | 146 | 146 | 146 | 146 |
| last contact error, largest | 1.03e-8 K | 1.03e-8 K | 1.03e-8 K | 1.03e-8 K | 1.03e-8 K |
| largest difference from the old rule | - | 1.1e-11 K | 7.4e-13 K | 8.5e-13 K | 8.5e-13 K |

- **The runs do test the branch:** the jump face is in it in 89 % of the solves. **All rules agree on the last contact error to 1.1e-11 K, so no change to the rule follows.**
- "Species only" takes the reconstructed species but keeps the donor cell's heat.
- The limit never acts here.
- Every run also reverses at the jump 3 to 9 times, early on. The differences therefore hold both effects.
- Not run at rest: gate 0.01 or the closure off, more than 40 steps, and a rule that changes the near-zero faces alone.

### Closed column, decaying wind

g = -10, 384 layers, 2200 s. Peak / last in K, largest of three seeds. [today: measured; A, B1c: computed]

**First test, gate 0.01 m/s, seeds 1-3. The failures stand as recorded.** Pass: no worse than the better of today's two, for peak and for last.

| 0.80/0.05 | today, closure off | today, closure on | A, closure on | B1c, closure on |
|---|---:|---:|---:|---:|
| 0.02 m/s, 27.5 s | 0.832 / 0.832 | 0.242 / 0.040 | 0.496 / 0.496 **fail** | 0.561 / 0.561 **fail** |
| 0.02 m/s, 110 s | 1.04 / 0.099 | 3.19 / 3.19 | 0.085 / 0.085 pass | 0.256 / 0.256 **fail** |
| 0.1 m/s, 27.5 s | 4.09 / 4.09 | 1.76 / 1.23 | 0.598 / 0.598 pass | 0.691 / 0.691 pass |
| 0.1 m/s, 110 s | 4.46 / 0.238 | 14.2 / 14.2 | 0.233 / 0.233 pass, narrowly | 0.159 / 0.159 pass |

**Confirmation, gate 0, new seeds 21-23, rule saved first.** Today's columns use gate 0.01.

| contact | wind, step | today, closure off | today, closure on | A, gate 0 | B1c, gate 0 |
|---|---|---:|---:|---:|---:|
| 0.80/0.05 | 0.02 m/s, 27.5 s | 0.829 / 0.829 | 0.202 / 0.0419 | 0.00045 / 0.00008 pass | 0.0014 / 0.00008 pass |
| | 0.02 m/s, 110 s | 1.03 / 0.0917 | 1.92 / 1.91 | 0.00013 / 0.00002 pass | 0.00037 / 0.00002 pass |
| | 0.1 m/s, 27.5 s | 4.09 / 4.09 | 1.76 / 1.22 | 0.0022 / 0.0004 pass | 0.0069 / 0.0004 pass |
| | 0.1 m/s, 110 s | 4.48 / 0.245 | 13.4 / 13.4 | 0.00066 / 0.00011 pass | 0.0018 / 0.00011 pass |
| 0.90/0.05 | 0.02 m/s, 27.5 s | 1.39 / 1.29 | 0.986 / 0.828 | 0.00062 / 0.00016 pass | 0.0029 / 0.00015 pass |
| | 0.02 m/s, 110 s | 149 / 95.7 | 70.7 / 70.7 | 0.00019 / 0.00004 pass | 0.00052 / 0.00004 pass |
| | 0.1 m/s, 27.5 s | 6.48 / 6.20 | 4.45 / 4.22 | 0.0031 / 0.00075 pass | 0.014 / 0.00075 pass |
| | 0.1 m/s, 110 s | 68.7 / 67.2 | 85.8 / 85.8 | 0.00096 / 0.0002 pass | 0.0025 / 0.00019 pass |

- **Name both errors.** Today without the closure ends the 0.80/0.05, 0.1 m/s, 110 s run near 0.24 K, but it was 4.5 K wrong on the way.
- **The layer count matters.** With 48 layers the 0.1 m/s cases give other sizes: at 27.5 s a peak of 0.473 K (off) and 0.444 K (on), against 4.07 and 1.75 K with 384 (seed 1).
- **Why the closure fails with today's solve:** the implicit part moves heat that does not match the gas it moves. Without the closure the explicit flux's own heat error partly cancels this. Taken apart for one case (0.80/0.05, 0.1 m/s, 110 s, seed 1). [computed]

### At rest with noise

0.80 and 0.90 over 0.05, 110 and 200 s, g = -10, 48 layers, six seeds, growth per step.

| | gate 0.01 (no face acts) | gate 0 |
|---|---:|---:|
| A, B1c | 1.0000 | 1.0000 |
| today, 0.80, 110 / 200 s | 0.995-1.011 / 1.10-1.12 | **1.19-1.30 / 24.5** |
| today, 0.90, 110 / 200 s | 2.28 / 3.58-3.60 | **15.9 / 479** |

**Today's solve is not safe with gate 0.**

### Moving contact

0.65/0.05, -40 m/s, 384 layers, 25 s, closure on. Peak / last in K. Explicit step 0.3125 s, the others 1.25 s.

| g | explicit | today, key on | A | B1c |
|---|---:|---:|---:|---:|
| 0 | 5.4e-12 / 5.4e-12 | 7.21 / not recorded | 0.194 / 0.097 | 0.131 / 0.049 |
| -0.001 | 1.0e-6 / 6.6e-7 | 7.22 / 6.57 | 0.200 / 0.119 | 0.128 / 0.058 |
| -10 | 0.0116 / 0.0070 | 7.25 / 6.60 | 0.223 / 0.124 | 0.148 / 0.069 |

A and B1c pass (within 0.3 K of the explicit peak). Gate 0 and 0.01 give the same digits where both were run (g = -0.001 and -10). At g = 0 only 0.01 was run for A and B1c.

**Without the closure, g = 0:** the coupling alone adds 0.98 K (key off) and 1.19 K (key on) at 0.3125 s, and 1.97 and 2.39 K at 0.625 s. A and B1c add at most 0.025 K. At 1.25 s the explicit scheme blows up, so step length and coupling cannot be separated there.

### Explicit scheme with gate 0

Safe in every case run: at rest, closed-column drift (0.80 and 0.90, 0.02 and 0.1 m/s), and the #494 contact at g = 0, -0.001 and -10. At 0.80/0.05 the drift peak falls from 0.665 to 0.0094 K (0.02 m/s) and from 0.140 to 0.047 K (0.1 m/s). Uniform gas is bitwise unchanged.

### Lasting wind

Verdicts only. **Sizes are in [STAGE4, section 4](STAGE4.md#4-lasting-wind)**. 0.80/0.05, g = -10, three seeds. "Pass" is no worse than today's better result.

| wind, step | today | A, gate 0.01 | A, gate 0 | B1c, gate 0.01 | B1c, gate 0 |
|---|---|---|---|---|---|
| 0.1 and 0.02 m/s, 27.5 and 44 s | valid | pass | pass | pass | pass |
| 0.1 and 0.02 m/s, 110 s | **invalid** | undecided | undecided | undecided | undecided |
| 0.005 m/s, 27.5 and 44 s | valid | **invalid** | pass | **fail** | pass |
| 0.005 m/s, 110 s | **invalid** | **invalid** | undecided | undecided | undecided |

- Undecided at 110 s: the runs of A and B1c are valid, but there is no valid run of today's solve to compare with. A at 0.005 m/s behind a gate of 0.01 is invalid because a face or two crosses the gate.
- **The explicit scheme in a lasting wind is published** in Sihe's part 3 note, section 8.4 ([my runs](https://github.com/cshsgy/snapy/blob/a719fc803cc7f48bcbe1302a8661119093be1f35/notes/454-part3-moving-contact.md?plain=1#L123), [Xinyue's 42 scored runs](https://github.com/cshsgy/snapy/blob/a719fc803cc7f48bcbe1302a8661119093be1f35/notes/454-part3-moving-contact.md?plain=1#L125)). With the closure at gate 0.01, all 10 contacts at 0.1 and 0.02 m/s pass Xinyue's saved rule, and all 3 at 0.005 m/s, below the gate, fail. Without the closure all 13 fail. None of the 42 runs used gate 0.

## 7. Cost and effects on other work

### Cost of A with the old rule

48 layers, FP64, one pinned thread, 2026-12-26, 20 rounds in rotating order, machine load 4 to 5 on 32 cores. Medians, us. [measured, stand-alone]

| input, closure on | today | **A, old rule, no limit** |
|---|---:|---:|
| at rest, 0.80/0.05, 2 passes | 15.4 | 14.20 |
| moving, 0.65/0.05, 1 pass | 15.5 | 7.31 |
| nearly empty layer, 2 passes | 15.6 | 14.38 |

**What the limit costs with the old rule: a first measurement, one session** on 2026-12-26, one column of 48 layers, FP64, closure on, in the stand-alone program: 20 rounds in rotating order, one pinned thread, load 4 to 5. Each program was run twice as identical copies; their medians differ by at most 0.09 us. Medians, us. [measured, stand-alone]

| input | today | A, limit off | **A, limit on** | the limit |
|---|---:|---:|---:|---:|
| at rest | 15.4 | 14.21 | **14.59** | +0.38, 2.6 % |
| moving | 15.5 | 7.33 | **7.68** | +0.35, 4.8 % |
| nearly empty layer | 15.6 | 14.43 | **14.81** | +0.38, 2.6 % |

- **In these inputs the limit does not act with the old rule.** A solve in which it acts has been timed only with rule K, where it cost 0.71 us. Those timings of rule K do not carry over.
- **Not included:** the closure. A with the closure and the old rule: 16.7 to 16.9 us against 15.4 us for today's solve without it, in [another session](https://github.com/jihenghu/snapy/blob/976f10af5bddff72af72983d7ad758aa8bd7b9d0/notes/454-gate0-smooth-cost/README.md).

### Price

**Sihe's rough price for A with the closure, the limit, its counters and the tests, FP64, CPU and CUDA, is 30-44 story points. Sihe has confirmed it for the old rule** ([Sihe's note, line 103](https://github.com/cshsgy/snapy/blob/a6ae03a94223f6eb724683e6b9e2d9cadb39f626/notes/454-part2-check.md?plain=1#L103)). It excludes reviews and research runs.

| part | story points |
|---|---:|
| **all: A, closure, limit, counters, tests; FP64, CPU and CUDA** | **30-44** |
| of which the core on CPU only | 23-33 |
| of which A3, the one-pass limit (was 3-4: the hand-over of face states is dropped) | 2-3 |
| of which C, tests (was 7-10: the kernel test and L9 are added) | 8-11 |

**Not priced:** a new face rule and its Jupiter runs; the study of the density term (section 6); B1c's retest with the limit; timing a solve in which the limit acts; a whole run that goes short without the limit.

### Cost, first timing (old rule)

One column of 48 layers, FP64, one CPU thread. [measured, stand-alone: today's kernels are snapy's own, A is my hand-written version without tangential momentum and input checks]

**Do not compare absolute times between sessions,** so not this table with the one above. Only differences within one session count. This table was timed once, with a load average of 31 to 38 on 32 cores. The busy machine is the most likely cause of its higher times; this is not proven. The same program on a quiet machine gives 15.2 us for today's solve and 13.6 us for A. The B1c estimate has the same basis as this table.

| | today | A | B1c |
|---|---|---|---|
| block | 3x3 | 3x3 | 3x3 |
| assembly | 15.6 us | 2.75 us per pass | 15.6 us, plus an update per pass [estimate] |
| elimination and solve | 6.7 us | 6.7 us per pass | 6.7 us per pass |
| species and energy | 0.75 us | 0.35 us | like A [estimate] |
| **one solve** | **23 us**, 1 pass | **19 us**, 2 passes | **29 us**, 2 passes [estimate] |

- **This timing left out one term.** `bench.cpp` did not add the corrected potential-energy work `W[drho]` to A's energy row, while the model has it. No error or growth figure uses that program. The term costs about 0.05 us, 0.4 % of a two-pass solve. It is in `bench.cpp` now, and the program checks the energy row too.
- **Passes:** 2 in 98-99 % of solves with strong noise, 3 in the rest, no cycling in these runs. [computed]
- **Memory:** about 6 more values per cell, on about 36. [counted]
- **The closure costs extra.** Sihe measured +19 % (one column) and +9 % (384 x 64 slab) per explicit step for the first form, and +7 to +11 % and +12 to +13 % for the later lean form ([part 3 note, R2.7](https://github.com/cshsgy/snapy/blob/3e2919418dc3386d4b3e5ccd39fcd89a1123ff99/notes/454-part3-moving-contact.md)). Both miss Sihe's 5 % bar.
- **Not measured:** a full stage with A, A together with the closure, CUDA.

### Effects

| with | effect of A or B1c | status |
|---|---|---|
| #480, second solve | It must repeat the *same* solve with the filter's exchange added to the right-hand side, and **replace** the first solve's transfers. Today it adds to them ([`hydro.cpp:567-590`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro.cpp#L567-L590)). No new opposing pair can then arise | computed in the model; code read |
| #480, factors | No loss: the partial matrix is already factorised again in the second solve ([`implicit_hydro.cpp:240-243`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_hydro.cpp#L240-L243)) | read |
| #488, donor clamp | It must limit the *final* net transfer. A brings its own limit for this (section 2). Today it limits the implicit part ([`vic_redistribute_impl.h:120-227`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/vic_redistribute_impl.h#L120-L227)). When it acts, pressure no longer matches the transfer | read. The limit was tested in the column model; **#488's own clamp did not act in any run** |
| acoustic filter | The filter does not change | computed, without the closure's own code |
| CUDA | The donor passes can loop inside the per-column kernel, as the donor cap does ([`implicit_dispatch.cu:69-122`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/implicit/implicit_dispatch.cu#L69-L122)). Assembly would move into that kernel | read; not run |
| CUDA graph capture | With the loop inside the kernel nothing is read back, so the graph does not depend on the data. The option must join the graph key ([`stage_executor.cpp:806-810`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/mesh/stage_executor.cpp#L806-L810)). It needs a pass limit and a meter for reaching it | read; not run |
| sedimentation | Face composition must be taken from the gas flux without the settling flux added at [`hydro_forward.cpp:793-801`](https://github.com/chengcli/snapy/blob/b495250d46ffa780a8ea830daa4243a84991971e/src/hydro/hydro_forward.cpp#L793-L801) | read; not run |
| clouds | Same formulas with a zero gas constant for condensate | derived; not run |
| full matrix (scheme 9), FP32 solve | Not derived, not run | unknown |

## 8. Test plan for a snapy build

**Rule for the fix tests:** each must fail before the change and pass after it. "Before" is today's solve without the closure, because the closure with it is refused. "After" is A with the closure, gate 0. The model's values are what to expect, not limits. **They come from runs with the old rule, without the limit on the net flux.** With the limit, T5 and H8 were repeated and do not change.

### Fix tests (fail before, pass after)

| | test | limit | before | A / B1c in the model |
|---|---|---|---|---|
| T1 | at rest; 0.65, 0.80, 0.90; g = 0 and -10; 110-250 s; filter off; 40 steps from 5e-5 m/s noise | peak <= 0.05 K, nothing rejected | fails, key off and on | 2e-5 / 1.1e-4 K without the closure |
| T2 | T1 at -10 with the filter, 8 columns | same | fails: up to 161 K | 6.2e-4 / 7.3e-4 K without the closure |
| T3 | moving, 0.65/0.05, -40 m/s, 1.25 s, 25 s; g = 0, -0.001, -10 | peak <= 0.3 K | fails: 9.83, 94.3, 99.7 K | 0.19-0.22 / 0.13-0.15 K |
| T4 | closed-column drift, 384 layers, section 6, all 8 cases | peak and last <= 0.1 K | fails: peak 0.83-149 K | at most 0.0031 / 0.014 K |
| T5 | lasting wind, section 6, 27.5 and 44 s, set-up and validity rule of STAGE4 | valid, peak <= 0.1 K | fails | verdicts in section 6 |
| T6 | one net transfer per face; species sum to it | no opposing pair; 1e-13 relative | not met with the filter on | by construction |
| T7 | A with the closure is **accepted** | runs | refused by the guard | - |

### Guard tests

The guard is in `HydroImpl::reset` on Sihe's branch ([`hydro.cpp:49-76`](https://github.com/cshsgy/snapy/blob/bede14e9930a65ac6919b5128e00b9555191436a/src/hydro/hydro.cpp#L49-L76) at `bede14e9930a65ac6919b5128e00b9555191436a`; the file is the same at `3e2919418dc3386d4b3e5ccd39fcd89a1123ff99`). It refuses the closure with each of these:

- `implicit-scheme` other than 0;
- `dynamics/perturbation`;
- `dynamics/perturbation-flux`;
- `dynamics/precision: float32`.

**The first must change to ask which solve is used, not whether there is one.** The other three stay.

- **Does it also rule out gate 0 with today's solve? Yes.** [read] The condition looks only at the closure's switch and the scheme, never at the gate, and it covers the vertical and the horizontal key.
- **With the #454 key:** a private merge refuses the two together, as wanted ([CARRYOVER-2026-12-25.md](CARRYOVER-2026-12-25.md), section 3).

| | test | before | after |
|---|---|---|---|
| G1 | today's solve with the closure, gate 0.01 **and** gate 0, vertical, horizontal, both | refused | **still refused** |
| G2 | A with the closure | refused | accepted (this is T7) |
| G3 | `implicit-scheme: 9` with the closure | refused | still refused |
| G4 | A without the closure (**proposal**) | - | refused, with a message naming the closure |
| G5 | FP32 with the closure | refused | still refused, until FP32 is tested |
| G6 | the closure with `perturbation` or `perturbation-flux` | refused | still refused |

**G4 is a proposal, not a required test.** It is for the team to decide. If it is accepted, it becomes required and its message is fixed. If not, A without the closure must be listed as a known failure: 173-205 K in the lasting wind ([STAGE4, section 4](STAGE4.md#4-lasting-wind)), measured with the old rule. It would also stop decks with uniform composition, where the closure changes nothing but costs time. A second open choice: with A, should a gate above 0 be refused, or should the default become 0?

### Tests of the limit

**The limit itself is tested on its kernel (K1 to K7); L3 to L9 are the runs around it.** The kernel tests replace the former L1 and L2, which passed under the old rule without the limit (lowest -5e-19 and 9.5e-9) and so did not test it.

**Kernel tests: all scored cases pass.** Script [limit_kernel.py](rule_k/limit_kernel.py), [output](rule_k/records_kernel/limit_kernel.txt), [criteria](rule_k/criteria_kernel.md) saved before the first run (SHA-256 `f84b5b6717bd3f367b883105d54ee8f10c0ef509fde994124366d0c8c0349897`). They call the limit of `two.py` and `netflux.py` directly, and the source lines of the limit in `bench.cpp`, copied out unchanged and compiled in a small frame. The transfers are prescribed, so the face rule plays no part. [computed]

| | case | expected | measured, worst of the three programs |
|---|---|---|---|
| K1, limit off | closed column of three layers; the middle one holds 0.5 of a gas, 0.3 leaves through each face | middle -0.1, outer +0.3 each, total unchanged | the same, to 1.1e-16 |
| K1, limit on | the same | middle 0, theta 5/6, outer +0.25 each, total unchanged | the same, to 1.1e-16 |
| K2 | middle already short (-0.01), 0.3 asked through each face | nothing leaves; the cell is flagged | both transfers 0, middle -0.01; flagged by all three |
| K3 | 500 closed columns of 40 layers, three gases, random transfers | heat and momentum of the withheld share are the donor cell's, and the column keeps both, to 1e-13 | 2.0e-16 and 1.0e-16 |
| K4 | the same columns | `sum_n F_n' = F'` to 1e-13 | 1.6e-16 |
| K5 | the same columns | nothing that began at or above 0 ends short (-1e-14); each gas conserved; the three programs agree | lowest -1.7e-16 (-1 without the limit); 7.7e-17; 3.9e-16 |
| K6 | the same, face heat made from the donor cell's state | no heat left by the limit, to 1e-13 | 1.8e-16 |
| K7, control | the same, with a mass transfer 5 % larger than the sum of the gases | the mismatch comes out as it went in, to 1e-13 | 3.0e-16 |

- **Counting short cells.** Only `two.py` can flag a short cell from which nothing leaves (`lim_negQ`, the largest shortage, not a number of cells), and only when its recorder is on. `netflux.py` and `bench.cpp` count the solves in which the limit acted, so they miss such a cell. The snapy build needs its own counter (L7).
- **Not covered:** the update of the cells is done by the script, with the formulas of the solve and zero gravity. No whole run is part of these tests.

**Runs around the limit.** The limits of L3 to L9 are proposed. L9 is in the test order (below) and stays labelled proposed. Each case runs with the limit off and on; "before" is A with the old rule and the limit off.

| | test | pass | before, in the model |
|---|---|---|---|
| L3 (whole run) | 0.80 over dry gas, +-5 m/s noise, 8 columns with the filter and the second solve, 40 steps of 110 and 250 s, seeds 1-2 | no gas below -1e-14 of the density after any stage | fails: -8.1e-13, -1.2e-11, -1.4e-11; one run passes |
| L4 | L3 | mass, each gas and energy conserved to 1e-12 relative | holds |
| L5 | T1 to T5, where nothing runs short | bitwise equal with the limit on and off | - |
| L6 | L3, and the same contact in one column (384 layers, 110 and 27.5 s, 2200 s) | contact error and transient at most 1 % larger than with the limit off | holds for the contact error; transient: not run without the limit |
| L7 | a cell already short before the vertical transfer | nothing leaves it; the case is counted and reported | kernel: K2 passes. In a whole run: not tested |
| L8 | the same cases across a block boundary, and CUDA against CPU | same result as one block; 1e-11 relative | not run |
| L9 (**proposed**) | heat and species of a face must belong together: a layer of 1e-8 vapour in 0.05 gas, 8 layers above the 0.80/0.05 contact, wind of `20 tanh((i - j)/2)` m/s blowing out of layer j, 384 layers, 110 and 27.5 s, 2200 s (case `em` in `rule_k/cases.py`). Valid only if the explicit species limiter cuts a gas on at least one face | contact temperature error: peak <= 3 K, last <= 1 K | passes: 1.91 / 0.26 and 2.47 / 0.09 K |

**L9 guards against a mismatch like rule K's,** which gave 58.5 / 29.8 K and 34.6 / 4.9 K. Its limit is proposed and was set after seeing the results. With the limit on, the old rule gives 2.08 / 0.29 and 2.46 / 0.09 K. A recorded one-column run in which the old rule goes short without the limit is still missing.

### Must hold throughout

| | test | limit |
|---|---|---|
| H1 | column conservation of mass, each species and total energy in T1 to T5, closed ends | relative drift <= 1e-12 (model: 3e-15 at rest) |
| H2 | **filter together with the closure's own code**, T2 and T3 on 8 columns | limits of T2 and T3. Growth in the model: section 3, closure on. T3 on 8 columns: not run |
| H3 | option off, against the parent commit, CPU and CUDA, filter on and off | bitwise equal |
| H4 | CUDA against CPU, one step of T2, T3 and T4 | 1e-11 relative (proposed) |
| H5 | graph capture against eager, where donors change between steps | bitwise equal, no recapture |
| H6 | a trace species near zero | K1 to K7, L3, L4 |
| H7 | time of the implicit stage, CPU and CUDA | <= 1.5 times today |
| H8 | smooth profiles with gate 0: space order, and error against the same build with the new scheme off | order >= 1.8; error <= 1.1 times that of the same build with the new scheme off, with the #454 key off and on, both at the peak over the run and at the last step. Order loss against the closure off is reported only. Agreed with Sihe and Xinyue after seeing the gate 0 results |
| H9 | clouds, settling, open ends; existing implicit, filter and graph suites | existing limits |

**Order:** T1 to T7, G1 to G6, K1 to K7, L3 to L7 and L9, H1 to H3 and H6 on CPU before any PR. Then L8. Then H4, H5 and H7 on CUDA, and H8 and H9.

## 9. Limits and what is untested

- **No snapy build of A or B1c.** Every number for them is from the column model.
- **Smooth profiles with gate 0.** The closure affects the density error on smooth profiles (part 3), and gate 0 lets it act on more faces.
- The filter with the closure's own code was run for growth and for contacts over dry gas only (sections 3 and 6). Not run: T3 on 8 columns; a case where #488's clamp acts; clouds and settling; CUDA and graph capture; FP32; the full matrix.
- Upward wind in the drift and lasting-wind cases; ends that let sound out; 0.90/0.05 as a moving contact with the closure.
- Contacts in the lasting wind move at most one layer.
- One temperature, one layer depth, water vapour in H2/He only.
- A face with exactly zero speed on both sides is not corrected, even with gate 0.
- The closure results apply to `27ee739dab9da0d711c320705b80c9af6f6faf0b` only.
- No proof covers gravity, the filter, the closure or a step in which the limit acts.
- **The old rule is provisional.** Its known misses are in section 2. Not tested: clouds, snapy itself, several blocks, scheme 9, CUDA, FP32. With the limit on, neither smooth profiles nor the lasting wind make it act, so they say nothing about a step in which it does.
- **Measured under rule K only, and not carried over to the old rule:** the timing of a solve in which the limit acts; the failures of the former tests L1 and L2 and of L3 without the limit; the sizes 0.0071 K and 0.0012 K; the -1.7e-13 of a cell already short; Sihe's check of the limit at `3ebe3f587d7534c788f71eb0987160950b5fbadb`.
- **A whole run in one column that goes short without the limit** is still missing. The kernel tests do not replace it.
- **Peak errors of 8.5 and 11.0 K** at strong contacts and large steps: section 6, "A known limitation". What the density term does elsewhere is not tested.
- **#496 is open:** no rule is shown to pass both the species limits and the Jupiter case. The old rule has not been run on that case.
- **B1c with the limit:** not run.

## 10. Corrections and sources

**Corrected while checking the tables**

| where | was | is |
|---|---|---|
| STAGE3, section 4, faces acting per stage at rest, gate 0 | 23 to 44 | 10 to 44 (`results3.txt`) |
| STAGE2, section 3, g = -1e-6, "as is" 1.0000 | A, B1 and B1c | A and B1c; B1 decays, 0.37-0.45 per step |
| STAGE4, section 2, A at 0.80/0.05, 0.1 m/s, 27.5 s, peak | 0.0023 | 0.0022 (rounding) |
| STAGE4, section 2, B1c at 0.90/0.05, 0.02 m/s, 27.5 s, last | 0.00016 | 0.00015 (rounding) |
| STAGE2, section 6, the timing program "matches the model to 4e-13" | read as all rows | mass, momentum, He and H2O only. The energy row was not compared, and it lacked the potential-energy term. With the term all five rows match to 6e-13 |
| section 7, timing program | complete | left out `W[drho]`; added 2026-12-26 |
| section 8, guard | named the column solve and FP32 only | four refusals; G6 added |
| "1.000 at tiny gravity" | no step given in places | 110 s only; 0.90/0.05 at 200 s grows 2.01 |

**Where a later stage replaces an earlier one**

| topic | earlier | used here |
|---|---|---|
| order of A and the closure | before it or with it (stages 2, 3) | with it (stage 4) |
| filter on | single column (stage 1) | 8 columns (stage 2) |
| B1 | option B with one entry changed (stage 1) | B1c (stage 2): B1 gives 37.6 K at a moving contact |
| gravity hypotheses of stage 1 | open | refuted (stage 2) |
| gate 0 | added after the results (stage 3) | confirmed with a rule saved first (stage 4) |
| explicit scheme in a lasting wind | held back (RULE4 and stage 4) | published in the part 3 note; section 6 |
| reversed and near-zero faces | rule K (this file, `3ebe3f587d7534c788f71eb0987160950b5fbadb` to `a3a8ee4b5c612a94611080d1b3bfb947db5dcbcc`) | donor cell, as in all stages: the old rule, provisional, 2026-12-26 |
| heat and species of rule K | "the explicit flux's own heat" with reconstructed species | mismatched where the explicit limiter cut a gas; K withdrawn 2026-12-26 |
| limit on the net flux | named as missing | section 2, 2026-12-26 |
| size of the heat left by the limit | 0.0071 K per solve, 0.0012 K per run | withdrawn 2026-12-26; bound and measured size in section 2 |
| "before" of the limit tests L1 to L3, L9 | A with rule K | A with the old rule: only L3 fails |
| limit tests L1 and L2 | whole runs, passing without the limit | replaced by the kernel tests K1 to K7, 2026-12-26 |

**Rules, saved before the runs:** `RULE.md`, `RULE2.md`, `RULE3.md`, `RULE4.md`. B1c was added after `RULE2.md` was saved.

**Data:** `results.csv` (section 3, filter off), `results2.txt` (sections 3, 5, 7 and the coupling figures), `results3.txt` (section 6, first test, rest, moving), `results4.txt` with `G_*.log` and `W_*.log` (section 6, confirmation, explicit, lasting wind). Section 5: [equations part](https://github.com/jihenghu/snapy/blob/b1ed5dbd1e7a465e1e15d34dc3fe1f4731fa7570/notes/454-equations-final.md) and #494. Commands are at the end of each stage note.

**Reproducing the results:** the scripts use the old rule without the limit unless told otherwise. That gives the results of `a9122e033beabffd78882fa0acf676d84b555027` bit for bit in the runs compared. **Design A needs the limit and the closure: set `LIM=1`** (`D_LIM=1` in `rule_k/wind_rules.py`) and switch the closure on in the run. Rules K, B and P need `RULE=...`, the build with `diag3.patch`, which keeps the face states, and the closure on.

**Timing:** `python bench.py` (build with `diag3.patch`), then `bench bench_rest.bin`, with `D 1` for the limit or `K` for rule K.

**The face rules, sections 2, 3 and 6:** [rule_k/README.md](rule_k/README.md) has the scripts, the run lists, the records and one command for each. `python rule_k/tables_d.py` prints the old rule's figures from the records and needs no snapy; `tables_dl.py` those of the runs with the limit on smooth profiles and in the lasting wind, and of limit 6; `tables.py` prints rule K's. `rule_k/LEFT_OUT.txt` lists what was left out.
