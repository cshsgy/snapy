# Gate 0 confirmed, and a lasting wind with the net-flux solve (#454 study, part 2, stage 4)

Continues [STAGE3.md](STAGE3.md). Code: cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b` (Sihe's closure on `b495250d46ffa780a8ea830daa4243a84991971e`) plus recording buffers (`diag3.patch`). CPU, FP64, H2/He/H2O, 348 K, filter off. "Current" is snapy's own column solve with the #454 key on. A and B1c are column models on snapy's explicit stage, not snapy code. "Gate" is `consistent-temperature-umin`. Errors are the largest |T - 348 K| in the 32 layers around the contact. Everything here is **computed** for sampled cases.

**Rule:** [RULE4.md](RULE4.md), saved 2026-12-25 22:19:58 UTC before any run of this stage, SHA-256 `4a4cbf807fc57141ff1e43e6725be447c6d4b0cb2ac3a755fcac2d53ea9aad43`, not changed.

## 1. Results

1. **Gate 0 is confirmed for A and for B1c** with new seeds: all four 0.80/0.05 drift cases pass, for every seed, at 0.007 K or less. The four 0.90/0.05 cases pass too, at 0.014 K or less.
2. **Gate 0 is safe in the explicit scheme** in every case run, and better than 0.01 m/s in the closed column.
3. **Gate 0 is still not safe with the current solve**: contacts at rest grow (STAGE3.md, section 4). The key is shared, so the default must not become 0 while that solve can be used with the closure.
4. **Lasting wind:** with the closure on, A and B1c stay within 0.013 K at 0.1 and 0.02 m/s at every step length, 110 s included. The current solve with the closure (gate 0.01) is 29 to 50 K wrong at 27.5 and 44 s.
5. **At 0.005 m/s this needs gate 0.** Behind a closed gate A is 51-60 K wrong and B1c 82 K.
6. **Without the closure A and B1c do not help in a lasting wind.** They are 173-205 K and 247 K wrong at 0.1 and 0.02 m/s; the current solve is 137-188 K wrong where valid. So A and the closure belong together. This replaces "the new solve comes first or together with it" in STAGE3.md.

## 2. Closed-column drift with gate 0

g = -10 m/s2, 384 layers, 2200 s, seeds 21-23. Peak over all steps / last step, K, largest of three seeds. A and B1c: closure on, gate 0. Current: gate 0.01.

| contact | wind, step | current off | current on | A | B1c | A | B1c |
|---|---|---:|---:|---:|---:|---|---|
| 0.80/0.05 | 0.02 m/s, 27.5 s | 0.829 / 0.829 | 0.202 / 0.0419 | 0.00045 / 0.00008 | 0.0014 / 0.00008 | pass | pass |
| | 0.02 m/s, 110 s | 1.03 / 0.0917 | 1.92 / 1.91 | 0.00013 / 0.00002 | 0.00037 / 0.00002 | pass | pass |
| | 0.1 m/s, 27.5 s | 4.09 / 4.09 | 1.76 / 1.22 | 0.0022 / 0.0004 | 0.0069 / 0.0004 | pass | pass |
| | 0.1 m/s, 110 s | 4.48 / 0.245 | 13.4 / 13.4 | 0.00066 / 0.00011 | 0.0018 / 0.00011 | pass | pass |
| 0.90/0.05 | 0.02 m/s, 27.5 s | 1.39 / 1.29 | 0.986 / 0.828 | 0.00062 / 0.00016 | 0.0029 / 0.00015 | pass | pass |
| | 0.02 m/s, 110 s | 149 / 95.7 | 70.7 / 70.7 | 0.00019 / 0.00004 | 0.00052 / 0.00004 | pass | pass |
| | 0.1 m/s, 27.5 s | 6.48 / 6.20 | 4.45 / 4.22 | 0.0031 / 0.00075 | 0.014 / 0.00075 | pass | pass |
| | 0.1 m/s, 110 s | 68.7 / 67.2 | 85.8 / 85.8 | 0.00096 / 0.0002 | 0.0025 / 0.00019 | pass | pass |

Every single seed passes as well (24 of 24 for each candidate). The gate-0.01 failures of stage 3 (A at 0.02 m/s, 27.5 s; B1c at 0.02 m/s, both steps) stand.

## 3. Explicit scheme with gate 0

0.3125 s steps. Peak / last step, K; closed column 2200 s, seeds 21-23, largest value.

| case | closure off | gate 0.01 | gate 0 | |
|---|---:|---:|---:|---|
| at rest, 0.80 | 0.0096 / 0.0096 | 0.0096 / 0.0096 | 0.00001 / 0.000002 | safe |
| at rest, 0.90 | 0.017 / 0.017 | 0.017 / 0.017 | 0.00001 / 0.000004 | safe |
| 0.02 m/s, 0.80 | 18.5 / 18.5 | 0.665 / 0.661 | 0.0094 / 0.0010 | safe |
| 0.02 m/s, 0.90 | 35.5 / 35.5 | 0.606 / 0.600 | 0.018 / 0.0063 | safe |
| 0.1 m/s, 0.80 | 54.0 / 54.0 | 0.140 / 0.099 | 0.047 / 0.0050 | safe |
| 0.1 m/s, 0.90 | 82.2 / 82.0 | 0.137 / 0.069 | 0.090 / 0.027 | safe |
| #494: 0.65, -40 m/s, g = 0 | 3.51 / 3.50 | 5e-12 | 5e-12 | safe |
| #494: g = -0.001 | 95.9 / 61.4 | 1.0e-6 | 1.0e-6 | safe |
| #494: g = -10 | 102 / 63.4 | 0.0116 / 0.0070 | 0.0116 / 0.0070 | safe |

- All 18 seed cases and the three moving cases pass: no rejected step, no larger error, and a largest vertical speed at the end within 7 % of the gate-0.01 value (limit 10 %).
- Uniform gas with gate 0 is bitwise equal to the closure being off after 20 steps, at g = 0 and -10.
- Not covered: smooth profiles. The closure lowers their density order (Xinyue's result), and gate 0 lets it act on more faces, so that cost needs its own test with gate 0.

## 4. Lasting wind

Set-up of `sustained-wind-setup.md` (SHA-256 `c1fafe18cab54151db9bb0a9ca8608be889d7dc41df6843a6486a795da2c04ab`) and its validity rule, unchanged. 48 layers, 8 columns, 0.80/0.05, g = -10, seeds 12-14, 5000 s at 0.1 m/s and 25,000 s otherwise.

**Wall rows.** At both ends A and B1c keep the explicit flux through the driver-filled face and add no implicit transfer: the gas enters and leaves with the explicit part only, and the implicit change sees a wall. The current solve treats the ends the same way. Checked on one stage of a developed contact: the implicit change of H2, He and H2O sums to zero over the column to 4e-16 of what is exchanged, and the explicit end fluxes are within 1 % of `rho V`. These are not open ends for sound waves.

**Checks first.**
- Uniform gas: 72 of 72 control runs pass for each candidate. Largest error 0.0019 K (limit 0.01); largest wind departure 0.8 % (limit 2 %).
- The driver reproduces a saved run of the current scheme to the printed digits, step by step, for the first 30 (closure on) to 100 (off) steps. After that the last digits differ, because the current scheme amplifies round-off: a change of 1e-13 at the start becomes about 1 K (off) and 15 K (on) in single cells at 44 s. The peak errors differ from the saved ones by 0.2 K or less.

Peak error, K, range over three seeds. (inv) = invalid by the rule, not scored.

| wind, step | current off | current on, 0.01 | A off | A on, 0.01 | A on, 0 | B1c off | B1c on, 0.01 | B1c on, 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1, 27.5 s | 188 | 48.7-49.7 | 173-176 | 0.013 | 0.013 | 247 | 0.013 | 0.013 |
| 0.1, 44 s | 140-141 | 29.1-30.5 | 184-189 | 0.013 | 0.013 | 247 | 0.013 | 0.013 |
| 0.1, 110 s | 53 (inv) | 65-66 (inv) | 196-205 | 0.013 | 0.013 | 247 | 0.012 | 0.012 |
| 0.02, 27.5 s | 187-188 | 47.4-47.7 | 190-198 | 0.013 | 0.013 | 247 | 0.013 | 0.013 |
| 0.02, 44 s | 137-138 | 29.0-29.9 | 181-185 | 0.013 | 0.013 | 247 | 0.013 | 0.013 |
| 0.02, 110 s | 88-91 (inv) | 59-61 (inv) | 197-204 | 0.013 | 0.013 | 247 | 0.013 | 0.013 |
| 0.005, 27.5 s | 51.8-51.9 | 51.8-51.9 | 59-61 (inv) | 51-57 (inv) | 0.006 | 82 | 82 | 0.006 |
| 0.005, 44 s | 29.5 | 29.5 | 58-59 (inv) | 57-60 (inv) | 0.006 | 82 | 82 | 0.006 |
| 0.005, 110 s | 8-12 (inv) | 36-39 (inv) | 58-60 (inv) | 59 (inv) | 0.006 | 82 | 82 | 0.006 |

Last-step errors are in `results4.txt`; for A and B1c with an open gate they equal the peak to within 0.0002 K.

**Score** (S1: no worse than the better of the current scheme's two; S2: closure on no worse than off in the same candidate; SMALL: at most 0.1 K):

| | A, 0.01 | A, 0 | B1c, 0.01 | B1c, 0 |
|---|---|---|---|---|
| 0.1 and 0.02 m/s, 27.5 and 44 s | S1, S2 pass, small | S1, S2 pass, small | S1, S2 pass, small | S1, S2 pass, small |
| 0.1 and 0.02 m/s, 110 s | S1 undecided, S2 pass, small | same | same | same |
| 0.005 m/s, 27.5 and 44 s | undecided, not small | S1 pass, S2 undecided, small | **S1 fail**, not small | S1, S2 pass, small |
| 0.005 m/s, 110 s | undecided, not small | undecided, small | S1 undecided, S2 pass, not small | S1 undecided, S2 pass, small |

- S1 is undecided at 110 s because every current-scheme run there is invalid. The A and B1c runs with the closure on are valid.
- A at 0.005 m/s with the gate at 0.01 is invalid because one or two faces cross the gate now and then. Its 51-60 K is therefore not scored, but it is no support for that gate.
- Gate 0 at 0.005 m/s lies outside the "gate closed" condition of the validity rule by construction. As RULE4.md says, the other conditions were applied.
- The comparison with the explicit scheme in this set-up is held back.

*Corrected in part 2: two roundings in the table of section 2 (0.0023 to 0.0022, 0.00016 to 0.00015).*

*Corrected on 2026-12-26: the list above and [RULE4.md](RULE4.md) say that the comparison with the explicit scheme is held back. That is out of date. The explicit runs are published in section 8.4 of Sihe's part 3 note: [mine](https://github.com/cshsgy/snapy/blob/a719fc803cc7f48bcbe1302a8661119093be1f35/notes/454-part3-moving-contact.md?plain=1#L123) and [Xinyue's 42 scored runs](https://github.com/cshsgy/snapy/blob/a719fc803cc7f48bcbe1302a8661119093be1f35/notes/454-part3-moving-contact.md?plain=1#L125).*

## 5. What this means

- **Choice:** still A, with B1c as fallback. The lasting wind does not separate them when the closure is on: both are within 0.001 K of each other. In the closed column A's peaks are two to five times smaller, but both are tiny. The reasons for A remain those of STAGE2.md.
- **Order:** A and the closure go in together. The closure with the current solve either grows at rest (gate 0) or makes the 110 s drift worse in most cases (gate 0.01); A without the closure is no better than today in a lasting wind, and worse at 44 s.
- **Gate:** 0 with A or B1c and in the explicit scheme; 0.01 m/s is a poor compromise that leaves winds below it uncorrected. The current solve has no good value.

## 6. Limits

- The contact travels one layer (500 m) in the lasting-wind runs at 0.1 and 0.02 m/s, and a quarter of one at 0.005 m/s. Longer travel is untested here; the -40 m/s case covers two layers.
- The lasting-wind runs used 48 layers and only 0.80/0.05. Downward wind only.
- Untested: a snapy build of A or B1c, the filter with the closure's own code, clouds and settling, CUDA, FP32, upward wind, ends open to sound waves, smooth profiles with gate 0.

## 7. Commands

Build and `run.sh` as in STAGE3.md, section 7.

| command | gives |
|---|---|
| `python jobs4.py` | the four job lists |
| `python gate0.py 7 g_imp.txt > G_imp.log`; `python gate0.py 7 g_exp.txt > G_exp.log` | sections 2, 3 |
| `python wind.py 8 ctl.txt > W_ctl.log`; `python wind.py 8 con.txt > W_con.log` | section 4 |
| `python wallrows.py`; `python wchk.py 0 [saved run]` | wall rows; round-off and driver check |
| `python score4.py gate0` (`explicit`, `control`, `wind`) | `results4.txt` |
