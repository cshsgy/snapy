# Rule for the linear stability of the coupled step (part 2, stage 1)

Written before any computation of this stage. Known beforehand: every measured growth factor in the equations part
(jihenghu/snapy b1ed5dbd), the in-solve note (7501354a) and the 150/250 s supplement (bd3f3642), including that the
combination "a+b" of the in-solve note grew at rest with gravity.

## Object

Phi is one complete step (three RK3 stages, each with explicit part, implicit solve and, where active, key, filter and second
solve). U is the balanced column at rest. The contact sits on the upwind switches, so Phi has no single derivative at U.
Its first-order part is H(d) = lim [Phi(U + e d) - Phi(U)]/e, positively homogeneous but only piecewise linear. A "branch" is
one fixed set of switch signs; on it H is a matrix M.

Norm: max(|T'| in K, 348 |p'/p|, 0.348 |v'| in m/s). Same as in the earlier notes.

## Quantities

- G: asymptotic growth per step = geometric mean of |H(d)|/|d| over the last 200 of 300 rescaled steps.
- rho(M): spectral radius of the Jacobian M of Phi at U + d on the state d reached by that iteration.
- Transient growth: largest |H^n(d)|/|d| over n <= 50 and all starts, plus the largest singular value of M^n on visited branches.
- Starts: 12 random velocity patterns, and 8 structured ones (temperature, vapour, pressure, velocity next to the contact, each
  with both signs).
- Cases: 0.65, 0.80, 0.90 over 0.05; gravity 0 and -10 m/s2; 110, 150, 200, 250 s; 48 layers of 500 m.

## Validation (must pass before option B is judged)

- V1. Prediction G of the analysis against the measured growth of the code (filter on, 8 columns, key in the first solve
  only, 0.80/0.05, -10 m/s2): |G - measured| <= 5 % of measured at each of 110, 150, 200 and 250 s.
  Measured: 1.006, 2.03, 1.10, 1.62.
- V2. Same for key off, 5 %: 1614, 3416, 4890 at 150, 200, 250 s.
- V3. Size of perturbation: G changes by <= 1 % (absolute 0.01 near 1) when it is made 10 times smaller, and rho(M) by <= 1 %
  when the difference increment is made 10 times smaller.
- V4. Where the state stays on one branch, rho(M) must agree with G within 1 %. Where it switches, say so; rho(M) is then not a
  growth factor and only G is used.
- If V1 fails at any step, the analysis is not validated there, and no claim that option B is stable is made from it at that step.

## Verdict per case

- STABLE (sampled): G <= 1.001 for every start, transient growth <= 10, and the nonlinear run below passes.
- UNSTABLE: G > 1.02 for any start.
- MARGINAL: anything between, or G <= 1.001 with transient growth > 10 or a failed nonlinear run.
- Nonlinear run: 40 steps from 5e-5 m/s noise, 12 patterns: passes if no run breaks and the largest |T - 348 K| is <= 0.1 K.
- "Stable" from this list means stable for the sampled starts. Only an analytic argument is called a proof.

Later changes to this rule are listed at the end of the note, with the reason.
