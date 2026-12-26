# Rule P: limits fixed before its first whole run

Rule P is rule K with one change: where a face takes the explicit flux's heat `G_A/A`, its species are `A_n/A` from the same limited explicit flux. Faces with reconstructed heat keep reconstructed species. One-pass limit and closure as in K. Proposed, not adopted.

1. **Thin and over-pressured layer** (`em:20:110`, `em:20:27.5`, `ep:0.05:110`, `ep:0.05:27.5`): peak temperature error (field `peak`, 32 layers around the contact) at most 0.1 K above the worse of B and D, all with the limit on. The peak over all layers (`peak_all`) is reported too.
2. **Bound on the heat left by the limit, shares of one sign:** below 0.1 K in every solve and summed over every run (`b_solve_K`, `b_run_K`), in all 39 limit cases. For shares of any sign there is no bound.
3. **Contacts at rest, moving and drifting:** last and peak error at most 1e-9 K above K's.
4. **Growth, closure on, filter on and off:** in every case (contrast, step, gravity) the largest growth is at most the larger of K's and 1.001, and the largest transient at most 1 % above K's.
5. **Conservation:** each species' column mass and the energy to 1e-13 relative; no species below -1e-14 of the density after any stage or step. The lowest value is reported.

A missed limit is reported. The rule is not tuned.
