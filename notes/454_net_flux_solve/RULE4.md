# Rule for confirming gate 0 and for the lasting wind with A and B1c

Written before any run of this stage; not changed afterwards. Known beforehand: all of stages 1 to 3, among them the gate-0 passes with seeds 1-3
(A at most 0.0022 K, B1c 0.0070 K) and two explicit gate-0 runs; the current scheme in the lasting wind at 27.5 s and 44 s for 0.1 and
0.02 m/s and at 27.5 s for 0.005 m/s (seeds 12-14). No lasting-wind run of A or B1c has been made.

Code: cshsgy/snapy 27ee739dab9da0d711c320705b80c9af6f6faf0b plus recording buffers (diag3.patch). "Current" = snapy's column solve,
#454 key on, filter off. A and B1c = the column models of stage 2 on snapy's explicit stage. "Gate" = consistent-temperature-umin.
Peak = largest |T - 348 K| over all steps; end = at the last step. Differences up to 0.001 K count as equal in task 1.

## 1. Gate 0
Seeds 21, 22, 23 (not used before). 384 layers of 500 m, closed ends, g = -10, 2200 s, noise uniform in +-5e-5 m/s.
### 1a. Closed-column drift, A and B1c, closure on, gate 0
0.80/0.05 and 0.90/0.05; 0.02 and 0.1 m/s; 27.5 and 110 s.
- Limit = the better of the current scheme with the closure off and with it on (gate 0.01), separately for peak and end, same seeds.
- A case passes if (i) the largest of the three seeds is within the limit formed from the largest of the three seeds, and (ii) each seed is
  within its own limit, both for peak and end. (i) and (ii) are reported separately.
- A current-scheme run that stops or is rejected sets no limit; if neither sets one, the candidate passes only if it is SMALL.
- SMALL: peak <= 0.1 K. Reported for every case.
- Gate 0 is CONFIRMED for a candidate if all four 0.80/0.05 cases pass (i) and (ii). 0.90/0.05 is reported separately; a failure there is stated with it.
### 1b. Explicit scheme, 0.3125 s, closure on, gate 0 against gate 0.01 (and closure off for reference)
- At rest with noise and drift at 0.02 and 0.1 m/s: 0.80/0.05 and 0.90/0.05. #494 moving contact: 0.65/0.05, -40 m/s, 25 s, g = 0, -0.001, -10.
- Uniform composition: closure on with gate 0 must be bitwise equal to closure off after 20 steps, g = 0 and -10.
- SAFE if in every case: no rejected or non-finite step; peak and end are at most those with gate 0.01 plus 0.001 K; the largest vertical
  speed at the end is at most 1.1 times that with gate 0.01; and the uniform case is bitwise equal.

## 2. Lasting wind
Set-up: sustained-wind-setup.md, SHA-256 c1fafe18cab54151db9bb0a9ca8608be889d7dc41df6843a6486a795da2c04ab, unchanged: 48 layers of 500 m, 8 columns,
driver-filled ends, seeds 12, 13, 14 (those of the current scheme's runs), 0.80/0.05, g = -10; 0.1 m/s for 5000 s, 0.02 and 0.005 m/s for 25,000 s,
or the next whole step. Steps 27.5, 44 and 110 s. Closure off; on with gate 0.01; on with gate 0.
### Control
A and B1c, uniform vapour 0.80 and 0.05, seed 12, winds 0.1, 0.02, 0.005, 0, all steps and closure settings, with the published thresholds: completes;
|T - 348| <= 0.01 K in the whole column at every step; mean wind of the 8 middle layers within 2 % (1e-4 m/s without wind).
Contact runs of a candidate are scored at a step length only if all its control runs there pass.
### Validity (rule of SHA-256 ec9b907c6f92d9f6a149d3e11b09e5d8e82620544ee7f9d6aac53b44c4f1b55b, unchanged)
V1 time mean of the near wind within 10 %; V2 within 20 % at 90 % of the steps; V3 completes; V4 (0.1 and 0.02 m/s) the closure acts, or with it
off would act, on an x1 face at 95 % of the steps and at each of the last 10; V5 (0.005 m/s) it acts on none.
V5 describes a closed gate, so it cannot be met with gate 0. Gate-0 runs at 0.005 m/s are therefore listed as "outside V5"; they are
checked against V1-V3 and V4 instead and never merged with the V5 cases. Invalid runs are listed and not scored.
### Score, per seed, both runs valid; a case passes if all three seeds pass, is undecided if any run is invalid
- S1: candidate, closure on, <= the better of the current scheme off and on (gate 0.01, valid runs only), for peak and for end.
- S2 (the existing score): closure on <= closure off + 0.05 K in peak, within the same candidate.
- SMALL: peak <= 0.1 K, as in the existing rule.
S1 is a weak bar, because the current scheme is about 50 K wrong; SMALL says whether the result is good.
A comparison with the explicit scheme in this set-up is held back and is not part of this score.
