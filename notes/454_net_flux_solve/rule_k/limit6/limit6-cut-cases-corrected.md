# Limit 6: the 38 cases where snapy's explicit species limiter cuts

> **Corrected 2026-12-26.** Replaces `limit6-cut-cases.md`, SHA-256 `2466810da1d35d2212e6892ef407dc21a15a003e74cd51344284313dc8da1b4b`. Three step-end entries were wrong (% of J):
>
> | Case | Rule | Old | New |
> |---|---|---:|---:|
> | `em:20:110` | B | +0.037 | **+0.131** |
> | `em:20:27.5` | B | -1.903 | -0.008 |
> | `em:20:27.5` | P | -0.772 | +0.001 |
>
> Reason: two ranges were mixed. Each rule's larger value was picked first, from the whole column or from around the layer, and then subtracted. The saved rule compares both rules over the same range and then takes the worse range.
> The "Step end" note, the last sentence of the caution on `em:20:110` and one line of the records list are corrected to match. All by-stage values are unchanged, and so are the 14 fails for B and 4 for P under the saved rule.
> All 38 rows were checked against the records of the later rerun, which equals the first test.

Recomputed from the run records of the first test, not from its text. **14 fails for B (largest +4.7074 %, `mv:.8:.05:0:40:11.25:5`), 4 for P (largest +5.3997 %, `mv:.8:.05:0:40:11.25:5`).**
4 cases fail for both; the same-direction-face hybrid brings the other 10 under 0.1 %. The limiter cuts in 38 of 73 cases, the same 38 for B, P and the old rule, and in none of the 51 recorded contacts.
These are CPU, FP64 runs of a column model (local commit 190c958f94a59355a4178cde9d67215704a320d4), closure on. They are not snapy runs of design A.

- **By stage** (decides limit 6, Slack event Ev0D04G32HLM): how much further than the old rule the rule goes beyond the starting range of any gas, largest over the column and over all stages and steps, in % of the initial
  water jump J. Fail above +0.1 %. Negative: less than the old rule. (`explicit-limiter-test-B-P.md` prints negative stage values as +0.000 outside the layers: rows 19, 21 and 24. No verdict changes.) Limit and rule: `RULE-explicit-limiter.md`.
- **Step end**: the same from the states at the end of each step only. Reported, does not decide. Under the saved rule only B in `em:20:110` is above 0.1 % (0.131 %); on Sihe's per-gas wording that value is 0.0009 %.
- **Layers (`em`, `ep`)**: J = 0.05, the water step at the layer's edge, and the worse of two ranges counts: the whole column and the cells around and above the layer.
- **w**: whole-column value; the step-end value for the range around the layer was not recorded. It cannot exceed the rule's own stage extreme, at most 0.0007 % of J here.
- **Species and sign**: of the rule's own largest extreme beyond the start, not of the excess. "Not recorded" where the range around the layer decides, because its species was not saved.
- **Hybrid**: B, but with the explicit flux's own values on same-direction faces that were cut. Run for the 14 fails only.

| # | Case | Set-up (water below/above; wind up is +) | B by stage | P by stage | B step end | P step end | B | P | Fails for | Hybrid by stage | B: species, sign | P: species, sign |
|---|---|---|---:|---:|---:|---:|---|---|---|---:|---|---|
| 1 | `em:20:110` | one nearly vapour-free layer above the 0.80/0.05 contact, wind 20 m/s away from it on both sides, dt 110 s, 2200 s | **+0.174** | +0.047 | **+0.131** | +0.018 | **FAIL** | pass | B only; hybrid passes | +0.047 | not recorded | H2O new maximum |
| 2 | `em:20:27.5` | one nearly vapour-free layer above the 0.80/0.05 contact, wind 20 m/s away from it on both sides, dt 27.5 s, 2200 s | +0.025 | +0.010 | -0.008 | +0.001 | pass | pass |  | not run | H2O new maximum | H2 new minimum |
| 3 | `ep:0.05:110` | one nearly vapour-free layer, over-pressured by 5 %, above the 0.80/0.05 contact, dt 110 s, 2200 s | +0.000 | +0.000 | +0.000 w | +0.000 w | pass | pass |  | not run | not recorded | not recorded |
| 4 | `ep:0.05:27.5` | one nearly vapour-free layer, over-pressured by 5 %, above the 0.80/0.05 contact, dt 27.5 s, 2200 s | +0.000 | +0.000 | +0.000 w | +0.000 w | pass | pass |  | not run | not recorded | not recorded |
| 5 | `mv:.8:.05:0:40:11.25:5` | contact 0.8/0.05, 348 K, g 0, wind +40 m/s, dt 11.25 s, 5 steps | **+4.707** | **+5.400** | -0.472 | -0.030 | **FAIL** | **FAIL** | B and P | +5.444 | H2O new maximum | H2O new maximum |
| 6 | `mv:.8:.05:0:-40:6.25:9` | contact 0.8/0.05, 348 K, g 0, wind -40 m/s, dt 6.25 s, 9 steps | **+2.440** | +0.000 | +0.000 | +0.000 | **FAIL** | pass | B only; hybrid passes | +0.014 | H2O new minimum | H2O new minimum |
| 7 | `mv:.8:.05:0:-40:11.25:5` | contact 0.8/0.05, 348 K, g 0, wind -40 m/s, dt 11.25 s, 5 steps | **+2.329** | +0.000 | +0.001 | +0.000 | **FAIL** | pass | B only; hybrid passes | +0.006 | H2O new minimum | H2O new minimum |
| 8 | `mv:.8:.05:-10:40:11.25:5` | contact 0.8/0.05, 348 K, g -10, wind +40 m/s, dt 11.25 s, 5 steps | **+4.103** | **+5.068** | -0.538 | -0.021 | **FAIL** | **FAIL** | B and P | +4.947 | H2O new maximum | H2O new maximum |
| 9 | `mv:.8:.05:-10:-40:6.25:9` | contact 0.8/0.05, 348 K, g -10, wind -40 m/s, dt 6.25 s, 9 steps | **+1.597** | +0.000 | +0.000 | +0.000 | **FAIL** | pass | B only; hybrid passes | -0.007 | H2O new minimum | H2O new minimum |
| 10 | `mv:.8:.05:-10:-40:11.25:5` | contact 0.8/0.05, 348 K, g -10, wind -40 m/s, dt 11.25 s, 5 steps | **+2.345** | +0.000 | +0.001 | +0.000 | **FAIL** | pass | B only; hybrid passes | -0.146 | H2O new minimum | H2O new minimum |
| 11 | `mv:.8:0:0:40:11.25:5` | contact 0.8/0, 348 K, g 0, wind +40 m/s, dt 11.25 s, 5 steps | **+4.482** | **+5.334** | -0.512 | -0.016 | **FAIL** | **FAIL** | B and P | +5.327 | H2O new maximum | H2O new maximum |
| 12 | `mv:.8:0:0:-40:6.25:9` | contact 0.8/0, 348 K, g 0, wind -40 m/s, dt 6.25 s, 9 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 13 | `mv:.8:0:0:-40:11.25:5` | contact 0.8/0, 348 K, g 0, wind -40 m/s, dt 11.25 s, 5 steps | +0.001 | +0.000 | +0.001 | +0.000 | pass | pass |  | not run | H2 new minimum | H2O new maximum |
| 14 | `mv:.8:0:-10:40:11.25:5` | contact 0.8/0, 348 K, g -10, wind +40 m/s, dt 11.25 s, 5 steps | **+3.936** | **+5.045** | -0.572 | -0.009 | **FAIL** | **FAIL** | B and P | +4.781 | H2O new maximum | H2O new maximum |
| 15 | `mv:.8:0:-10:-40:6.25:9` | contact 0.8/0, 348 K, g -10, wind -40 m/s, dt 6.25 s, 9 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 16 | `mv:.8:0:-10:-40:11.25:5` | contact 0.8/0, 348 K, g -10, wind -40 m/s, dt 11.25 s, 5 steps | +0.001 | +0.000 | +0.001 | +0.000 | pass | pass |  | not run | H2 new minimum | H2O new maximum |
| 17 | `T2:.65:.05:0:-100:3:16:348:300` | contact 0.65/0.05, 348/300 K, g 0, wind -100 m/s, dt 3 s, 16 steps | **+3.484** | +0.000 | +0.000 | +0.000 | **FAIL** | pass | B only; hybrid passes | -0.021 | H2O new minimum | H2O new minimum |
| 18 | `T2:.894:.009:0:-30.3:7.76:8:292:275` | contact 0.894/0.009, 292/275 K, g 0, wind -30.3 m/s, dt 7.76 s, 8 steps | **+1.010** | +0.000 | +0.000 | +0.000 | **FAIL** | pass | B only; hybrid passes | +0.000 | H2O new minimum | H2 new minimum |
| 19 | `GB` | 0.65/0.05, 300 K, wind 130 sin(pi z/L), 48 layers, g -10, dt 4 s, 6 steps | -1.090 | +0.000 | -0.013 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 20 | `GD` | 0.65/0.45/0.25/0.05 in quarters, else as GB | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 21 | `mv:.95:.05:0:40:11.25:5` | contact 0.95/0.05, 348 K, g 0, wind +40 m/s, dt 11.25 s, 5 steps | **+0.355** | -0.062 | -0.247 | -0.002 | **FAIL** | pass | B only; hybrid passes | -0.179 | H2O new maximum | H2O new maximum |
| 22 | `mv:.95:.05:0:-40:11.25:5` | contact 0.95/0.05, 348 K, g 0, wind -40 m/s, dt 11.25 s, 5 steps | **+2.721** | +0.000 | +0.001 | +0.000 | **FAIL** | pass | B only; hybrid passes | +0.000 | H2O new minimum | H2 new minimum |
| 23 | `mv:.95:.05:0:4:112.5:20` | contact 0.95/0.05, 348 K, g 0, wind +4 m/s, dt 112.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2 new minimum | H2 new minimum |
| 24 | `mv:.95:.05:-10:40:11.25:5` | contact 0.95/0.05, 348 K, g -10, wind +40 m/s, dt 11.25 s, 5 steps | -0.071 | -0.393 | -0.179 | -0.003 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 25 | `mv:.95:.05:-10:-40:11.25:5` | contact 0.95/0.05, 348 K, g -10, wind -40 m/s, dt 11.25 s, 5 steps | **+2.619** | +0.000 | +0.001 | +0.000 | **FAIL** | pass | B only; hybrid passes | +0.000 | H2O new minimum | H2 new minimum |
| 26 | `mv:.95:.05:-10:4:112.5:20` | contact 0.95/0.05, 348 K, g -10, wind +4 m/s, dt 112.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | He new maximum | He new maximum |
| 27 | `mv:.8:0:0:4:62.5:20` | contact 0.8/0, 348 K, g 0, wind +4 m/s, dt 62.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | He new maximum | He new maximum |
| 28 | `mv:.8:0:0:4:112.5:20` | contact 0.8/0, 348 K, g 0, wind +4 m/s, dt 112.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 29 | `mv:.8:0:0:-4:62.5:20` | contact 0.8/0, 348 K, g 0, wind -4 m/s, dt 62.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 30 | `mv:.8:0:0:-4:112.5:20` | contact 0.8/0, 348 K, g 0, wind -4 m/s, dt 112.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 31 | `mv:.8:0:-10:4:62.5:20` | contact 0.8/0, 348 K, g -10, wind +4 m/s, dt 62.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | He new maximum | He new maximum |
| 32 | `mv:.8:0:-10:4:112.5:20` | contact 0.8/0, 348 K, g -10, wind +4 m/s, dt 112.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 33 | `mv:.8:0:-10:-4:62.5:20` | contact 0.8/0, 348 K, g -10, wind -4 m/s, dt 62.5 s, 20 steps | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 34 | `mv:.8:0:-10:-4:112.5:20` | contact 0.8/0, 348 K, g -10, wind -4 m/s, dt 112.5 s, 20 steps | +0.001 | +0.001 | +0.001 | +0.001 | pass | pass |  | not run | H2 new minimum | H2 new minimum |
| 35 | `ns:110:1:20` | 0.80/0.05 at rest with +-20 m/s noise, seed 1, g -10, dt 110 s, 2200 s | +0.002 | +0.002 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 36 | `ns:110:2:20` | 0.80/0.05 at rest with +-20 m/s noise, seed 2, g -10, dt 110 s, 2200 s | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 37 | `ns:110:3:20` | 0.80/0.05 at rest with +-20 m/s noise, seed 3, g -10, dt 110 s, 2200 s | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2O new maximum | H2O new maximum |
| 38 | `ns:27.5:2:20` | 0.80/0.05 at rest with +-20 m/s noise, seed 2, g -10, dt 27.5 s, 2200 s | +0.000 | +0.000 | +0.000 | +0.000 | pass | pass |  | not run | H2 new minimum | H2 new minimum |

## One caution on `em:20:110`
B's fail there (+0.174 %) comes only from the range around the layer. On the whole column it is +0.020 %, a pass. Both use J = 0.05. The later rerun kept each gas and sign apart, scaled by that gas's own
jump at the contact, over the whole column, as in Slack event Ev0D144VHS2C. **By stage, that reading gives 13 fails for B (`em:20:110` passes, +0.002 %) and the same 4 for P;** the largest are again +4.71 % and +5.40 %.
The other 13 B cases fail on either reading, so the verdict does not change. This paragraph uses the rerun's saved records (SHA-256 `92a818038dce1c90a02aa52d30c3639ab4131974bbe2da224a18d54c4cb67e0e`); in the table only the step-end values of the layers `em` come from a rerun.

## Records used (SHA-256)
| Records | SHA-256 |
|---|---|
| 4 layer runs | `0836d1a1d7d7c060a271c170879389d829b46d0a55e6ff0fc0e1e326abce1baf` |
| 69 other new cases | `42c0324947131e0850df08ff219402ef4f90b376ebc0c799140ad7071f82ffb4` |
| recorded contacts, part 1 | `141e282115ecd70347b9a92d3a151c14e6fa6dc68a9ce9d2b081fd14a5330c9f` |
| recorded contacts, part 2 | `18ca13ed192ce2ffbd87886503ffff9dc57e3bf3635098417bdb6fe7d840a991` |
| hybrids | `d6f2991bf974b95f5de4d832f4d851f491057fee7d9453220c32f6f1d6ac770e` |
| step-end values of the layers `em` (rerun with stage records) | `a707b102277cf6ffd18ec8d2c81acc36766da9ed63e978b324cf5c724aa467a3` |

## Appendix: LATER addendum on the limit 6 wording, unchanged text
Not part of the rule as saved. Written 2026-12-26 06:57 UTC, after the first runs had finished; SHA-256 of the separate file `60a443ac9b4c12d40519f2432addf041a381288be3341e386d93424d516d5970`. Its reading "end of every step decides" is **superseded**
by Slack event Ev0D04G32HLM: stages decide.

~~~text
# Addendum to RULE-explicit-limiter.md (SHA-256 4c3ace2100dc73ac23811de77cf4a23786de8b95399f07a09bfe4be2b6f82076, not edited)
Written 2026-12-26T06:57:11Z. Source: Sihe, Slack event Ev0D144VHS2C, message time 2026-12-26T06:41:39Z.

**Order of events.** Sihe's wording came before the rule file was saved (06:45:21Z) and before the first run, so no run had finished then. It did not reach me until all runs of the first job had finished (01:55 EST). This addendum is therefore written after I had seen those results.

## Limit 6, final wording
For B and for P, per species: the overshoot above the initial maximum, and separately the undershoot below the initial minimum, may exceed the old rule's (D) by at most 0.1 % of the contact's initial jump in that species. Each is the peak over all steps and the whole column. Main with the option off is reported beside it and does not set the limit.

## Differences from the saved text
| | saved | final |
|---|---|---|
| when | after any solve (stage) or step | over all steps |
| species, sign | largest of all gases and both signs | each gas, maximum and minimum apart |
| scale | water jump | that gas's own jump at the contact |
| layer runs | J = 0.05 (layer edge); also a range local to the layer | jump of the 0.80/0.05 contact in the same column; whole column only |

## How I apply it
- "All steps" = the state at the end of every step. I already know that the first job's excess lies inside the step, so **this reading decides the verdict**. The same comparison is therefore also given for the states inside the step (after each Runge-Kutta average, and the solve's own increment), marked as not in the wording.
- Over- and undershoot are at least 0: a negative signed value (the extreme never reached) counts as 0 in the difference to D. Signed values are tabulated.
- Jump = start values on the two sides of mid-column; GD (several jumps): the gas's initial range. If it is zero, the limit is undefined and only the absolute excess is given.
- A case counts for a rule if the explicit limiter cut in that rule's run. Cut: factor below 1 - 1e-10 where the uncut transfer is above 1e-14 of the donor cell's mass (unchanged). Counts at 1e-12 are kept as a check.
- Rules, cases, settings and limits 1-5 unchanged. All cases are rerun because distinct faces, sign, step and level were not recorded; each rerun must equal its record.
~~~
