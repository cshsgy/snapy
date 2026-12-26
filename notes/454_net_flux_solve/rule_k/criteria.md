# Limit on the net species flux: criteria fixed before any limited run
Formula. Increments are per stage at full dt; faces interior; dz layer depth. After the side iteration has settled, with Fn = y_f F:
  Q_n,i = max(0, u_n,i + [L_n + div(a_n)]_i)            content after everything except the x1 transfer
  O_n,i = (max(Fn_i+1/2,0) + max(-Fn_i-1/2,0))/dz        what the cell sends out
  theta_n,i = min(1, Q_n,i/O_n,i)                        1 where nothing leaves
  Fn' = theta_n(donor) Fn, donor = lower cell if Fn>0 else upper;  W_n = Fn - Fn' (withheld)
  F' = F - sum W_n;  G' = G - sum W_n (cp_n T + w^2/2)(donor);  momentum transfer reduced by sum W_n w(donor)
One pass, no tuned number, no margin. Applied in every solve; the matrix is not solved again. Not applied (bitwise same path) if no theta < 1.
C1 six dry-gas runs: no species below -1e-14 of the density after any stage or step.
C2 species and energy conserved to 1e-13 relative (unlimited runs: 5e-15).
C3 runs in which no theta < 1 occurs: final state bitwise equal to the unlimited run.
C4 last and peak contact temperature error not larger than unlimited by more than 1 % in dry, drift, noise, moving cases.
C5 growth: no case above 1.001 where the unlimited run is not; transient not more than 1 % larger.
C6 harder case em: one layer of 1e-8 vapour in 0.05 gas, 8 layers above the 0.80/0.05 contact, wind V tanh((i-j)/2), V=20 m/s away from it, steps 110 and 27.5 s, 2200 s: C1, C2, C4 again. It must be short without the limit, with outflow through both faces, to count as a test.
Growth subset: filter on, closure on, 0.65 and 0.90 at 110 and 250 s; filter on, closure off, 0.90 at 250 s; plus 0.80 over dry gas at 110 and 250 s (closure on), where the limit can act.

## Added after the first em result (em at 110 s: outflow through one face only, no shortage without the limit, so not a valid C6 test)
C6b case ep: the same 1e-8 layer at rest with its pressure raised by 5 % at the same temperature, so that it expands through both faces; 110 and 27.5 s, 2200 s. Same criteria as C6. The limit and the criteria are unchanged.
