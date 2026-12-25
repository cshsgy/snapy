# Rule for part 2, stage 2 (filter, face density, step length, hypotheses)

Written before any computation of this stage. Known beforehand: all of stage 1 (jihenghu/snapy eb457942), the measured filter-on
growth, the moving-contact figures 3.51, 4.49, 8.955 and 9.83 K, and that switching the density reference off brought growth back
at rest in the current scheme (1.50 and 8.50 per 110 s step, at g = -1e-6 m/s2).

Candidates. A: net-flux solve. B1: option B on today's matrix with the one momentum-row entry changed. Both with the pressure response
to composition. Second solve: "own" = as #480 now, its own transfer with its own donor; "net" = the same solve repeated with the
filter's exchange added to its right-hand side, so that each face has one net transfer. Both are run; "net" is the proposal.

Definitions of G (long-run growth per step of the linearised step), norm and transient growth: as in RULE.md of stage 1.

## 1. Filter and second solve (48 layers x 8 periodic columns, configured CFL 1.2, width per step 1200 m/s, as in the measurement)

- V1. A reimplemented step (own column solve, own filter) agrees with snapy's step to 1e-6 of the change.
- V2. Its G for the current scheme, key in the first solve, 0.80/0.05, g = -10, is within 5 % of the measured 1.006, 2.035, 1.105, 1.62 at 110, 150, 200, 250 s.
- V3. Repeating with a perturbation 10 times smaller changes G by at most 1 %; otherwise the dependence is reported with the result.
- If V1 or V2 fails, no stability claim with the filter is made from this analysis.
- Verdicts: UNSTABLE if the largest G over the starts > 1.02. STABLE if G <= 1.001, transient growth <= 10, and 40 nonlinear steps from
  5e-5 m/s noise keep |T - 348 K| <= 0.1 K with no rejected step. MARGINAL otherwise.
- At least 8 starts per case, random in every column and structured. Cases: 0.65, 0.80, 0.90; g = 0 and -10; four steps.
  The filter needs g < 0, so g = 0 can only be run with it off; g = -1e-6 stands in and is labelled so.

## 2. Face density (single column, filter off, and one check with the filter on)

- Three settings of the explicit reconstruction: as is; density reference off; face density computed from face pressure, face composition and a reconstructed temperature.
- At rest, g = -10 and -1e-6, 0.80 and 0.90, 110 and 200 s, at least five seeds.
- "Brings growth back": every seed with the setting is above every seed without it, and the largest G > 1.02.
- "No effect": G <= 1.001 for all seeds in both, or the two ranges overlap.

## 3. Step length against coupling (0.65/0.05, -40 m/s, g = 0, 25 s, peak |T - 348 K| over the central 32 layers)

- Coupling part at step dt = implicit(dt) - explicit(dt). Step part = implicit(dt) - implicit(0.3125 s).
- An explicit run counts only if it finishes with no rejected step and its peak changes by less than 20 % from that at half the step.
- If no explicit run counts at a step, the two parts are "not separable" at that step, and only their sum is given.

## 4. Hypotheses

- H1 "gravity in the momentum row feeds option B's mode": drop only h g drho from the solve's momentum row. Supported if G <= 1.02 in all
  tested unstable cases; refuted if G stays above 1.02 with at least half of the original excess over 1 in any case; else unsettled.
- H2 "the leftover heat error drives the pressure change's growth": reset T to 348 K after each step, p and composition kept. Same limits.
- H3 "the windows in the step come from the hard upwind switch": blend the switch over a width that scales with the transfers, steps 100 to 250 s.
  Supported if the windows (G > 1.02) disappear or move; refuted if the same steps stay above 1.02; else unsettled.

Changes to this rule after the first run are listed in the note.
