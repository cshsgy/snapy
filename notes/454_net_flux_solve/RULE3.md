# Rule for the drift row and the joint test with Sihe's closure

Written before any run of this stage. Known beforehand: all of stages 1 and 2; Sihe's posted figures (0.1 m/s: 27.5 s 4.07 -> 1.19 K;
110 s 0.09-0.24 -> 12.9-14.2 K; 0.02 m/s, 110 s 0.035-0.099 -> 1.81-3.19 K; closure off -> on); a 48-layer repeat by another worker of
mine that did not reproduce them (110 s: 1.2-2.1 -> 8.0 K; 27.5 s: 0.47 -> 0.44 K); column solve with the closure at -40 m/s, 7.2 K
with the key on; my trial face density at -40 m/s (0.1-0.2 K with A and B1c).

Code: cshsgy/snapy 27ee739dab9da0d711c320705b80c9af6f6faf0b plus recording buffers. "Current" = snapy's column solve, #454 key on,
filter off. A and B1c = stage 2's column model on snapy's explicit stage. Closure on = the deck key, gate at its default 0.01 m/s.

## 1. Closed column, decaying wind
0.80/0.05 over one face, g = -10, 348 K, 384 layers of 500 m, closed ends, uniform downward wind 0.02 or 0.1 m/s plus 5e-5 m/s noise,
seeds 1-3, 2200 s, steps 27.5 and 110 s. Error: largest |T - 348 K| in the 32 layers around the middle, at the end and over all steps.
- Reproduced: each of Sihe's figures within 25 %, or inside Sihe's seed range widened by 25 %, at the end time (Sihe's measure).
  If not, the difference is reported before any conclusion.
- PASS for a candidate (given in the brief): at each wind and step, error(candidate, closure on) <= min(error(current, off), error(current, on)).
  Compared as the largest over the seeds, for the peak over all steps and for the end value; both must hold. Differences below 0.001 K count as equal.
- Also given: the same candidate with the closure off and on; no pass or fail.
- Faces acting: x1 faces changed by the closure, per step over the three stages. If none acted, the case tests nothing and is marked so.

## 2. Which input produces the error (current scheme, 110 s, 0.1 m/s)
Swap one input at a time between the closure-off and closure-on explicit stage and repeat the 20 steps.
An input "produces" the error if swapping it alone gives at least half of the closure-on error and undoing it alone removes at least half.

## 3. Joint design
- Rest, noise 5e-5 m/s, g = -10, 0.80 and 0.90, 110 and 200 s, 6 seeds, growth over the last 200 of 300 steps:
  PASS if growth <= 1.001 for every seed with the closure on. Because the gate keeps the closure off there, the same with the gate at 0.
- Moving, 0.65/0.05, -40 m/s, g = -0.001 and -10, 25 s, 1.25 s steps: PASS if the peak with the closure on is <= 0.3 K
  (T3/T13 of stage 2) of the explicit peak with the closure on.
- Gate: compare the explicit fluxes and the result just below and just above 0.01 m/s. Descriptive.
Changes after the first run are listed in the note.
