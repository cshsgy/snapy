# #419 L4.3 block-boundary / flux-reversal checks at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5 (tree == (a) 4a81816b)

Script bb_l4.py (sha256 568396137051090b..., as committed at f2435074; the copy in this directory, c873d5f99ea6da56..., adds recording fields only; scoring = gates_l4_rule.py 728e28a8 semantics on a two-block snapy.Mesh). Deck: dry rule-pass deck widened to 32x8 (x2 0-3.2 km, periodic), no bubble, uniform u2 = +/-10 m/s, nb2 = 2 (block face at x2 = 1.6 km) or 1 (control); pulse (radius 600 m, peak at b) touching the face on the upwind side. 100 steps, cfl 0.9.
Command: `python bb_l4.py --snapy <tree> --arm <arm> --device <cpu|cuda> --nb2 <2|1> --wind <10|-10> --steps 100 --out <json> --state-out <pt>`; CPU once, CUDA (L40S) twice.

## Step 1, first RK stage, at the block face (nb2 = 2)

| arm | device | wind | dt (s) | rows w/ pulse flux | pulse flux sign == mass flux sign | pulse transfer / donor cap (max) | uniform flux/mass flux vs r0 (max rel) | limit | pulse flux / donor-cell flux (min-max) | both sides agree |
|---|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | cpu | +10 | 0.5191 | 5 | True | 4.325e-03 | 2.220e-16 | 2.22e-16 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyoff64 | cpu | -10 | 0.5191 | 5 | True | 4.325e-03 | 2.220e-16 | 2.22e-16 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyoff64 | cuda | +10 | 0.5191 | 5 | True | 4.325e-03 | 2.220e-16 | 2.22e-16 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyoff64 | cuda | -10 | 0.5191 | 5 | True | 4.325e-03 | 2.220e-16 | 2.22e-16 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32 | cpu | +10 | 0.5191 | 5 | True | 4.325e-03 | 2.182e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32 | cpu | -10 | 0.5191 | 5 | True | 4.325e-03 | 2.182e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32 | cuda | +10 | 0.5191 | 5 | True | 4.325e-03 | 1.632e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32 | cuda | -10 | 0.5191 | 5 | True | 4.325e-03 | 2.203e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32tr32 | cpu | +10 | 0.5191 | 5 | True | 4.325e-03 | 2.182e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32tr32 | cpu | -10 | 0.5191 | 5 | True | 4.325e-03 | 2.182e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32tr32 | cuda | +10 | 0.5191 | 5 | True | 4.325e-03 | 1.632e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |
| keyon32tr32 | cuda | -10 | 0.5191 | 5 | True | 4.325e-03 | 2.203e-07 | 4.77e-07 (pass) | 0.292-0.333 | F2 0.0e+00, mass 0.0e+00 |

Uniform-ratio limit = k_face * u_face with u_face the unit roundoff of the face-flux dtype: 2 u_64 for keyoff64, 8 u_32 for the key-on arms (scalar.cpp forms the face ratio from policy.cast(kFlux, u)). The pulse flux / donor-cell flux column is weno5's face value against the donor cell average, a number only.

## Step 1 pulse exchange between the blocks (nb2 = 2)

| arm | device | wind | upwind -> downwind | downwind gain (rel. to pulse inventory) | upwind loss | sum (rel) | limit 16 u_p | balanced | gain > 0 |
|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | cpu | +10 | 0 -> 1 | 5.5120e-04 | 5.5120e-04 | 2.97e-17 | 1.78e-15 | True | True |
| keyoff64 | cpu | -10 | 1 -> 0 | 5.5120e-04 | 5.5120e-04 | 2.91e-17 | 1.78e-15 | True | True |
| keyoff64 | cuda | +10 | 0 -> 1 | 5.5120e-04 | 5.5120e-04 | -1.40e-16 | 1.78e-15 | True | True |
| keyoff64 | cuda | -10 | 1 -> 0 | 5.5120e-04 | 5.5120e-04 | 2.86e-17 | 1.78e-15 | True | True |
| keyon32 | cpu | +10 | 0 -> 1 | 5.5120e-04 | 5.5120e-04 | -1.09e-17 | 1.78e-15 | True | True |
| keyon32 | cpu | -10 | 1 -> 0 | 5.5120e-04 | 5.5120e-04 | -9.10e-17 | 1.78e-15 | True | True |
| keyon32 | cuda | +10 | 0 -> 1 | 5.5120e-04 | 5.5120e-04 | -1.24e-16 | 1.78e-15 | True | True |
| keyon32 | cuda | -10 | 1 -> 0 | 5.5120e-04 | 5.5120e-04 | 3.89e-17 | 1.78e-15 | True | True |
| keyon32tr32 | cpu | +10 | 0 -> 1 | 5.5120e-04 | 5.5119e-04 | 1.01e-08 | 9.54e-07 | True | True |
| keyon32tr32 | cpu | -10 | 1 -> 0 | 5.5120e-04 | 5.5119e-04 | 1.01e-08 | 9.54e-07 | True | True |
| keyon32tr32 | cuda | +10 | 0 -> 1 | 5.5120e-04 | 5.5118e-04 | 2.72e-08 | 9.54e-07 | True | True |
| keyon32tr32 | cuda | -10 | 1 -> 0 | 5.5120e-04 | 5.5120e-04 | -3.08e-10 | 9.54e-07 | True | True |

## Gates at N = 1 and N = 100 over all owned cells (nb2 = 2)

| arm | device | wind | N | gate 1 inv (uniform, pulse) | gate 3 neg / viol / census | rule cell drift | D 0..N | D 1..N | limit | headroom | pass | plain drift (old limit) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | cpu | +10 | 1 | 2.0e-16, 0.0e+00 (pass) | 0 / 0 / 11532 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 6.66e-16 (pass) |
| keyoff64 | cpu | +10 | 100 | 0.0e+00, 3.4e-16 (pass) | 0 / 0 / 11532 | 3.220e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 22x | True/True | 3.66e-15 (pass) |
| keyoff64 | cpu | -10 | 1 | 2.0e-16, 0.0e+00 (pass) | 0 / 0 / 11532 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 6.66e-16 (pass) |
| keyoff64 | cpu | -10 | 100 | 0.0e+00, 1.7e-16 (pass) | 0 / 0 / 11532 | 3.220e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 22x | True/True | 3.66e-15 (pass) |
| keyoff64 | cuda | +10 | 1 | 2.0e-16, 0.0e+00 (pass) | 0 / 0 / 14880 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 4.44e-16 (pass) |
| keyoff64 | cuda | +10 | 100 | 2.0e-16, 3.4e-16 (pass) | 0 / 0 / 14880 | 2.331e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 30x | True/True | 2.33e-15 (pass) |
| keyoff64 | cuda | -10 | 1 | 2.0e-16, 0.0e+00 (pass) | 0 / 0 / 14880 | 4.441e-16 | 0.0000e+00 | 0.0000e+00 | 7.11e-15 | 16x | True/True | 4.44e-16 (pass) |
| keyoff64 | cuda | -10 | 100 | 2.0e-16, 3.4e-16 (pass) | 0 / 0 / 14880 | 2.331e-15 | 0.0000e+00 | 0.0000e+00 | 7.11e-14 | 30x | True/True | 2.33e-15 (pass) |
| keyon32 | cpu | +10 | 1 | 2.0e-16, 0.0e+00 (pass) | 0 / 0 / 9614 | 3.561e-10 | 1.2401e-02 | 1.2142e-02 | 4.73e-08 | 133x | True/True | 6.84e-10 (fail) |
| keyon32 | cpu | +10 | 100 | 8.1e-16, 6.8e-16 (pass) | 0 / 0 / 9614 | 8.370e-09 | 1.2401e-02 | 1.2142e-02 | 4.73e-07 | 57x | True/True | 8.49e-09 (fail) |
| keyon32 | cpu | -10 | 1 | 2.0e-16, 0.0e+00 (pass) | 0 / 0 / 9614 | 3.561e-10 | 1.2401e-02 | 1.2142e-02 | 4.73e-08 | 133x | True/True | 6.84e-10 (fail) |
| keyon32 | cpu | -10 | 100 | 8.1e-16, 0.0e+00 (pass) | 0 / 0 / 9614 | 8.370e-09 | 1.2401e-02 | 1.2142e-02 | 4.73e-07 | 57x | True/True | 8.49e-09 (fail) |
| keyon32 | cuda | +10 | 1 | 0.0e+00, 1.7e-16 (pass) | 0 / 0 / 9640 | 4.043e-10 | 1.2401e-02 | 1.2142e-02 | 4.73e-08 | 117x | True/True | 6.11e-10 (fail) |
| keyon32 | cuda | +10 | 100 | 0.0e+00, 1.7e-16 (pass) | 0 / 0 / 9640 | 8.076e-09 | 1.2401e-02 | 1.2142e-02 | 4.73e-07 | 59x | True/True | 8.06e-09 (fail) |
| keyon32 | cuda | -10 | 1 | 0.0e+00, 0.0e+00 (pass) | 0 / 0 / 9641 | 4.043e-10 | 1.2401e-02 | 1.2142e-02 | 4.73e-08 | 117x | True/True | 6.11e-10 (fail) |
| keyon32 | cuda | -10 | 100 | 0.0e+00, 3.4e-16 (pass) | 0 / 0 / 9641 | 8.076e-09 | 1.2401e-02 | 1.2142e-02 | 4.73e-07 | 59x | True/True | 8.06e-09 (fail) |
| keyon32tr32 | cpu | +10 | 1 | 4.2e-09, 1.0e-08 (pass) | 0 / 0 / 10285 | 1.091e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-06 | 35x | True/True | 1.07e-07 (pass) |
| keyon32tr32 | cpu | +10 | 100 | 8.3e-08, 1.1e-07 (pass) | 0 / 0 / 10285 | 9.370e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-05 | 41x | True/True | 9.09e-07 (pass) |
| keyon32tr32 | cpu | -10 | 1 | 4.2e-09, 1.0e-08 (pass) | 0 / 0 / 10285 | 1.091e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-06 | 35x | True/True | 1.07e-07 (pass) |
| keyon32tr32 | cpu | -10 | 100 | 8.3e-08, 1.4e-07 (pass) | 0 / 0 / 10285 | 9.370e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-05 | 41x | True/True | 9.09e-07 (pass) |
| keyon32tr32 | cuda | +10 | 1 | 8.3e-09, 2.7e-08 (pass) | 0 / 0 / 10361 | 7.275e-08 | 1.2401e-02 | 1.2142e-02 | 3.81e-06 | 52x | True/True | 8.33e-08 (pass) |
| keyon32tr32 | cuda | +10 | 100 | 9.4e-08, 3.0e-08 (pass) | 0 / 0 / 10361 | 6.910e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-05 | 55x | True/True | 6.91e-07 (pass) |
| keyon32tr32 | cuda | -10 | 1 | 8.3e-09, 3.1e-10 (pass) | 0 / 0 / 10362 | 7.275e-08 | 1.2401e-02 | 1.2142e-02 | 3.81e-06 | 52x | True/True | 8.33e-08 (pass) |
| keyon32tr32 | cuda | -10 | 100 | 9.4e-08, 1.3e-07 (pass) | 0 / 0 / 10362 | 6.910e-07 | 1.2401e-02 | 1.2142e-02 | 3.81e-05 | 55x | True/True | 6.91e-07 (pass) |

N=0 seeding offsets (uniform tracer, vs mean r0): keyoff64 4.441e-16, keyon32 3.391e-10, keyon32tr32 3.870e-08.

## Block-boundary effect and reproducibility

```
keyoff64     wind p cpu        nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyoff64     wind p cuda_run1  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyoff64     wind p cuda_run2  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyoff64     wind p nb2 cuda run1 vs run2: bitwise=True max 0.000e+00
keyoff64     wind p nb1 cuda run1 vs run2: bitwise=True max 0.000e+00
keyoff64     wind m cpu        nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyoff64     wind m cuda_run1  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyoff64     wind m cuda_run2  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyoff64     wind m nb2 cuda run1 vs run2: bitwise=True max 0.000e+00
keyoff64     wind m nb1 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32      wind p cpu        nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32      wind p cuda_run1  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32      wind p cuda_run2  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32      wind p nb2 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32      wind p nb1 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32      wind m cpu        nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32      wind m cuda_run1  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32      wind m cuda_run2  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32      wind m nb2 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32      wind m nb1 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32tr32  wind p cpu        nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32tr32  wind p cuda_run1  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32tr32  wind p cuda_run2  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32tr32  wind p nb2 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32tr32  wind p nb1 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32tr32  wind m cpu        nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32tr32  wind m cuda_run1  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32tr32  wind m cuda_run2  nb2 vs nb1: scalar_s 0.000e+00 hydro_u 0.000e+00 rho_d 0.000e+00 bitwise=True
keyon32tr32  wind m nb2 cuda run1 vs run2: bitwise=True max 0.000e+00
keyon32tr32  wind m nb1 cuda run1 vs run2: bitwise=True max 0.000e+00
--- mirror +u2 vs -u2 (nb2=2), per-row pulse flux / donor-cell flux and |pulse flux|
keyoff64     cpu        |pulse flux| +u2 vs -u2 max rel diff 0.000e+00 (limit 2.22e-16, pass=True); donor-cell ratio max |diff| 0.0
keyoff64     cuda_run1  |pulse flux| +u2 vs -u2 max rel diff 4.130e-15 (limit 2.22e-16, pass=False); donor-cell ratio max |diff| 0.0
keyon32      cpu        |pulse flux| +u2 vs -u2 max rel diff 0.000e+00 (limit 4.77e-07, pass=True); donor-cell ratio max |diff| 0.0
keyon32      cuda_run1  |pulse flux| +u2 vs -u2 max rel diff 1.893e-07 (limit 4.77e-07, pass=True); donor-cell ratio max |diff| 4.618623000718358e-08
keyon32tr32  cpu        |pulse flux| +u2 vs -u2 max rel diff 0.000e+00 (limit 4.77e-07, pass=True); donor-cell ratio max |diff| 0.0
keyon32tr32  cuda_run1  |pulse flux| +u2 vs -u2 max rel diff 1.893e-07 (limit 4.77e-07, pass=True); donor-cell ratio max |diff| 4.618623039576164e-08
```

All-pass flags: keyoff64_m_nb1_cpu True, keyoff64_m_nb1_cuda_run1 True, keyoff64_m_nb1_cuda_run2 True, keyoff64_m_nb2_cpu True, keyoff64_m_nb2_cuda_run1 True, keyoff64_m_nb2_cuda_run2 True, keyoff64_p_nb1_cpu True, keyoff64_p_nb1_cuda_run1 True, keyoff64_p_nb1_cuda_run2 True, keyoff64_p_nb2_cpu True, keyoff64_p_nb2_cuda_run1 True, keyoff64_p_nb2_cuda_run2 True, keyon32_m_nb1_cpu True, keyon32_m_nb1_cuda_run1 True, keyon32_m_nb1_cuda_run2 True, keyon32_m_nb2_cpu True, keyon32_m_nb2_cuda_run1 True, keyon32_m_nb2_cuda_run2 True, keyon32_p_nb1_cpu True, keyon32_p_nb1_cuda_run1 True, keyon32_p_nb1_cuda_run2 True, keyon32_p_nb2_cpu True, keyon32_p_nb2_cuda_run1 True, keyon32_p_nb2_cuda_run2 True, keyon32tr32_m_nb1_cpu True, keyon32tr32_m_nb1_cuda_run1 True, keyon32tr32_m_nb1_cuda_run2 True, keyon32tr32_m_nb2_cpu True, keyon32tr32_m_nb2_cuda_run1 True, keyon32tr32_m_nb2_cuda_run2 True, keyon32tr32_p_nb1_cpu True, keyon32tr32_p_nb1_cuda_run1 True, keyon32tr32_p_nb1_cuda_run2 True, keyon32tr32_p_nb2_cpu True, keyon32tr32_p_nb2_cuda_run1 True, keyon32tr32_p_nb2_cuda_run2 True
