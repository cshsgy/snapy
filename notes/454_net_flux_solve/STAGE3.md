# Decaying wind, and the net-flux solve together with Sihe's closure (#454 study, part 2, stage 3)

Continues [STAGE2.md](STAGE2.md). Continued in [STAGE4.md](STAGE4.md), which confirms gate 0 and replaces the order given in section 5. Code: cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b` (the closure on `b495250d46ffa780a8ea830daa4243a84991971e`, the #454 head, not moved), plus recording buffers (`diag3.patch`). CPU, FP64, H2/He/H2O, 348 K, filter off. "Current" is snapy's own column solve with the #454 key on. A and B1c are the stage 2 column models on snapy's explicit stage. All of this is **computed** for sampled cases unless marked.

## 1. Results

1. Sihe's closed-column figures reproduce to every posted digit.
2. **Closure as delivered (gate 0.01 m/s):** A passes 3 of the 4 drift cases, B1c 2 of 4.
3. **The rest of the error comes from the gate.** With the gate at 0, both pass all four, at 0.007 K or less, and stay stable at rest. The current solve does not: it needs the gate.
4. **Why the current solve fails with the closure:** its implicit part moves heat that does not match the gas it moves. Without the closure, the explicit flux's own heat error partly cancels this. The closure removes the explicit error, and the implicit one is left.
5. **Choice between A and B1c:** unchanged, A. The evidence for it is a little stronger.

## 2. Closed column, decaying wind

0.80/0.05, g = -10 m/s2, 384 layers of 500 m, closed ends, uniform downward wind plus 5e-5 m/s noise, seeds 1-3, 2200 s. Largest |T - 348 K| in the 32 layers around the contact.

**Reproduction** (end value, seeds 1-3, closure off -> on):

| case | Sihe | here |
|---|---|---|
| 0.1 m/s, 110 s | 0.090-0.238 -> 12.9-14.2 K | 0.090-0.238 -> 12.9-14.2 K |
| 0.02 m/s, 110 s | 0.035-0.099 -> 1.81-3.19 K | 0.035-0.099 -> 1.81-3.19 K |
| 0.1 m/s, 27.5 s | 4.07 -> 1.19 K (seed 1) | 4.074 -> 1.192 K |
| 0.1 m/s, explicit 0.3125 s | 54.007 -> 0.0996 K | 54.01 -> 0.0996 K |

An earlier repeat of mine gave other sizes because it used 48 layers. With 48 layers this script gives those values too (27.5 s: peak 0.473 -> 0.444 K). There the ends stop the wind sooner.

*Assumed, not stated in Sihe's note:* noise uniform in +-5e-5 m/s from torch's generator; error over the central 32 layers, as in Sihe's test script. The match suggests both are right.

**Score.** Rule: candidate with the closure on no worse than the better of the current scheme's two, for the peak over all steps *and* the end value, largest of three seeds.

| wind, step | | current off | current on | A off | A on | B1c off | B1c on | A on, gate 0 | B1c on, gate 0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 m/s, 27.5 s | peak | 0.832 | 0.242 | 1.05 | 0.496 | 1.25 | 0.561 | 0.000449 | 0.00139 |
| 0.02 m/s, 27.5 s | end | 0.832 | 0.04 | 1.05 | 0.496 | 1.25 | 0.561 | 8.2e-05 | 8.19e-05 |
| 0.02 m/s, 110 s | peak | 1.04 | 3.19 | 0.344 | 0.085 | 0.316 | 0.256 | 0.000133 | 0.000377 |
| 0.02 m/s, 110 s | end | 0.0993 | 3.19 | 0.344 | 0.085 | 0.316 | 0.256 | 2.23e-05 | 2.22e-05 |
| 0.1 m/s, 27.5 s | peak | 4.09 | 1.76 | 5.12 | 0.598 | 6.1 | 0.691 | 0.00225 | 0.00696 |
| 0.1 m/s, 27.5 s | end | 4.09 | 1.23 | 5.12 | 0.598 | 6.1 | 0.691 | 0.000398 | 0.000398 |
| 0.1 m/s, 110 s | peak | 4.46 | 14.2 | 1.71 | 0.233 | 1.57 | 0.159 | 0.000661 | 0.00184 |
| 0.1 m/s, 110 s | end | 0.238 | 14.2 | 1.71 | 0.233 | 1.57 | 0.159 | 0.000111 | 0.000109 |

- **A, closure on:** passes at 0.1 m/s (both steps) and at 0.02 m/s, 110 s. **Fails** at 0.02 m/s, 27.5 s (0.496 against 0.242 K).
- **B1c, closure on:** passes at 0.1 m/s (both steps). **Fails** at 0.02 m/s, both steps.
- **A's pass at 0.1 m/s, 110 s is narrow:** end value 0.233 against 0.238 K. Seed by seed it would fail in two of three, where the current scheme without the closure ends at 0.09 K.
- That 0.09 K is the end of a run that reached 4.46 K on the way. The end value alone flatters the current scheme.
- **Within each candidate** the closure always helps: by 2 to 9 times for A, and by 1.2 to 10 times for B1c.
- **Gate 0 was added after these results** and is not part of the scored row.

**Wind near the contact** (mean of 8 layers, 0.1 m/s, closure on, seed 1; m/s, downward negative):

| scheme, step | after 1 step | 2 steps | 550 s | 1100 s | 2200 s |
|---|---:|---:|---:|---:|---:|
| current, 27.5 s | -0.091 | -0.071 | +0.008 | -0.0003 | 0.0000 |
| A, 27.5 s | -0.092 | -0.068 | +0.008 | -0.0003 | 0.0000 |
| current, 110 s | -0.039 | +0.003 | -0.004 | +0.0006 | +0.0001 |
| A, 110 s | -0.034 | -0.001 | +0.001 | 0.0000 | 0.0000 |

This is a test of a dying wind, not of a lasting one.

**Faces where the closure acted** (x1, per step, three stages):

| case, closure on | current | A | B1c |
|---|---|---|---|
| 0.1 m/s, 110 s | up to 20, in 9-10 of 20 steps | up to 29, in 3 | up to 28, in 3 |
| 0.1 m/s, 27.5 s | up to 69, in 16-17 of 80 | up to 69, in 15 | up to 69, in 16 |
| 0.02 m/s, 110 s | up to 12, in 5-14 of 20 | up to 14, in 1 | up to 14, in 1 |
| 0.02 m/s, 27.5 s | up to 56, in 7 of 80 | up to 57, in 6 | up to 57, in 6 |

In the current scheme at 110 s the contact keeps moving by itself, so the closure acts for longer.

## 3. Why the current solve fails with the closure

0.80/0.05, 0.1 m/s, 110 s, seed 1. The matrix of the current solve is built from cell values, so the closure reaches it only through the explicit fluxes. My model of the current scheme gives snapy's result to all printed digits here.

**What enters at the contact face** (first stage of the first step; the donor is the light gas above):

| | closure off | closure on |
|---|---:|---:|
| face density, donor side, kg/m3 | 0.01235 | 0.00661 |
| face density, other side | 0.01520 | 0.02088 |
| vapour fraction, donor side | 0.05 | 0.05 |
| face temperature, donor / other side, K | 186 / 478 | 348 / 348 |
| enthalpy moved per kg, J/kg | 2.15e6 | 4.01e6 |
| explicit mass transfer, kg/m2 | -0.136 | -0.073 |
| implicit mass transfer | +0.089 | +0.113 |
| net | -0.047 | +0.040 |
| heat error of the explicit part, kJ/m2 | +253 | 0 |
| heat error of the implicit part | -148 | -138 |
| sum | +105 | -138 |

"Heat error" is the enthalpy moved minus that of the same species at 348 K. Summed over the first six steps it is -88 kJ/m2 with the closure off (the signs alternate) and -831 kJ/m2 with it on (always negative).

**One input at a time.** Values from the closure-on explicit stage put into the closure-off run, at every stage; end error after 20 steps:

| input | swapped alone | all swapped but this one |
|---|---:|---:|
| none / all | 0.09 K | 14.2 K |
| **enthalpy per kg** (the face temperature) | **32.3 K** | **0.70 K** |
| density in the mass flux | 1.5 K | 27.5 K |
| face speed in the mass flux | 0.14 K | 16.5 K |
| vapour and helium fraction | 0.09 K | not run; the closure does not change it |
| momentum increment | 1.1 K | 13.8 K |

By the saved rule **the enthalpy is the input that produces the error**, and the only one. The corrected density works the other way and reduces it.

**The fault is in the solve, not in the closure.** Keeping today's matrix and only making the net transfer carry the explicit flux's own composition and enthalpy takes the end error from 14.2 K to 0.15 K (0.0001 K with the gate at 0). So the cause is found for this case. Other contrasts and steps were not taken apart in this way.

## 4. Joint design

**How A takes its face values from the closure.** Nothing in the closure's formula changes, and A needs no new input:

1. The closure sets the face density, `rho_f = p_f/(R(y_f) T_f)`. The Riemann solver turns the faces into the explicit transfers A (mass), A_n (species) and G_A (energy).
2. A reads `y_f = A_n/A` and `H_f = G_A/A` from those transfers. With the closure on, `H_f` is the enthalpy of that gas at the reconstructed temperature.
3. The net transfer F moves `y_f F` and `H_f F`. If F changes direction, A uses the new donor *cell's* composition and enthalpy, which are consistent already.
4. The implicit part keeps the cell densities: impedance `Z = rho c`, and the donor cell's density in `F = h rho_d S`. The face density enters only through A.
5. **One setting changes: the gate is 0 when A is used.** The deck key `consistent-temperature-umin: 0` does that today. In the explicit scheme the closure stays as Sihe delivered it.

**What the 0.01 m/s gate does.** It is a hard switch. Same smeared contact, uniform downward wind:

| wind, m/s | face temperature, donor side | explicit mass flux at the contact, kg/m2 per 110 s |
|---|---:|---:|
| 0.0099 | 188.8 K | -0.0134 |
| 0.0101 | 348.0 K | -0.0074 |

- The mass flux drops by 45 % and the heat per kg nearly doubles when the wind crosses the gate.
- Just below it nothing is corrected. With A at 110 s, a starting wind of 0.0095 m/s, below the gate throughout, ends 0.16 K wrong, more than 0.02 m/s does (0.08 K).
- In a decaying wind the flow always passes through that uncorrected range. That is where A's remaining 0.09-0.6 K comes from: with the gate at 0 it is at most 0.002 K.
- For the current solve the gate has no good value. With the gate at 0, contacts at rest grow; at 0.01 m/s, a wind of 0.0095 m/s at the start still ends at 4.1 K (0.13 K with the closure off), because the contact's own motion later crosses the gate.

**At rest**, noise 5e-5 m/s, g = -10 m/s2, 48 layers, 6 seeds, growth per step:

| scheme | closure off, or on with gate 0.01 | closure on, gate 0 |
|---|---:|---:|
| A, all four cases | 1.0000 | 1.0000 |
| B1c, all four | 1.0000 | 1.0000 |
| current, 0.80, 110 / 200 s | 0.995-1.011 / 1.10-1.12 | 1.19-1.30 / 24.5 |
| current, 0.90, 110 / 200 s | 2.28 / 3.59 | 15.9 / 479 |

With the gate at 0.01 no face acts at rest, so that column says nothing about the closure. The gate-0 column does: 10 to 44 faces acted per stage in A and B1c (corrected; this said 23 to 44). **A and B1c pass**, with less temporary growth than without the closure (below 1, against up to 4.3).

**Moving contact**, 0.65/0.05, -40 m/s, 384 layers, 25 s. Peak error in K; implicit step 1.25 s, explicit 0.3125 s:

| g, m/s2 | closure | explicit | current | A | B1c |
|---|---|---:|---:|---:|---:|
| -0.001 | off | 95.87 | 94.32 | 95.98 | 96.24 |
| -0.001 | on | 1.0e-6 | 7.22 | **0.200** | **0.128** |
| -10 | off | 101.6 | 99.7 | 101.6 | 101.8 |
| -10 | on | 0.0116 | 7.25 | **0.223** | **0.148** |
| 0 | on | 6.4e-9 (Sihe) | 7.21 (other worker of mine) | 0.194 | 0.131 |

A and B1c **pass** (within 0.3 K of the explicit peak). The gate makes no difference at this speed.

**My earlier trial density against Sihe's closure.** STAGE2.md section 3 gave 0.200 and 0.128 K at g = -0.001, and 0.223 and 0.148 K at -10, with the same settings. Sihe's closure gives the same printed digits. The formula is the same: density from the face's own pressure and composition and a WENO5-reconstructed temperature. The differences: my trial had no gate, acted on every face and not only where composition varies, and existed only in the balanced reconstruction, so it did nothing at g = 0.

## 5. What this means for the choice

- **A stays first**, for the reasons in STAGE2.md, and it passes one drift case more than B1c. With the gate at 0 A's peaks are about a third of B1c's, both tiny. For moving contacts B1c is slightly better (0.13 against 0.20 K).
- With the closure ungated, today's matrix with consistent face values and *without* the one-entry change is stable at rest too (4 cases, 6 seeds). That route would depend on the closure always being on.
- **Order:** the closure must not be used with the current solve. The new solve comes first or together with it.

## 6. Limits

- Not done: a snapy build of A or B1c, the filter together with the closure's own code, clouds, CUDA, FP32 (the closure skips the FP32 split path), upward wind, 0.90/0.05 in the drift row, lasting wind with A and B1c.
- Gate 0 in the explicit scheme was run in two cases only (0.80/0.05, 2200 s): peak 0.141 -> 0.047 K at 0.1 m/s, and 0.0097 -> 9e-6 K at rest.
- A face with exactly zero speed on both sides is left uncorrected even with the gate at 0.

**Rule:** `RULE3.md`, saved 2026-12-25 22:04:12 UTC before any run, SHA-256 `a7778b5123a96053571709460ca10d020feacf222ce5634d90055ef063a0c0b5`. *Added after the first results:* everything with the gate at 0, the winds around the gate, today's matrix with consistent values, and the 48-layer check. Thresholds did not change.

## 7. Commands

Build `27ee739d` with `diag3.patch` (records the solve's inputs and the face states, and counts the faces where the closure acts). `PYTHONPATH` names that install and this directory, `TESTS` its tests directory; `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`. Output is in `results3.txt`. The first number is the count of processes.

| command | section |
|---|---|
| `python drift.py 6 on:0:0.1:110:1 on:1:0.1:110:1 A:1:0.1:110:1 ...` (scheme:closure:wind:step:seed[:layers]); `UMIN=0` sets the gate; then `python score.py` on the logs | 2, 4 |
| `python swap.py 5 C 1 off,all,h,rsyp` and `r`, `s`, `p`, `y`, `syhp`, `ryhp`, `rsyh`; `python heat.py` | 3 |
| `python gate.py` | 4, gate |
| `python joint.py 9 rest:A:1:0:.8:110:1 ...` (scheme:closure:gate:contrast:step:seed) and `mov:A:1:.01:-10:1.25 ...` (scheme:closure:gate:g:step) | 4 |
