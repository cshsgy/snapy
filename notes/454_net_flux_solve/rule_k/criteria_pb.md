# Rules P and B with the closure off and in a lasting wind: comparison rule fixed before the runs

These are flags for the choice between P and B. They are not pass limits for design A, which requires the closure. The rules and `criteria_p.md` are not changed.

**Which cases separated K from the old rule D.** A growth case is one contrast, step and gravity; its value is the largest over all starts. K and D count as different in a case if, for any one start, the growth per step differs by more than 1e-5, the largest transient by more than 0.1 %, or the 40-step peak by more than 1 %. A lasting-wind run counts as different if the peak or the last temperature error differs by more than 1e-6 K. All closure-off growth cases (filter on 12, filter off 24) and all 81 lasting-wind runs of design A (closure off; closure on with gate 0.01 and 0) are run, whether or not K and D differ there.

**Flags for P and for B**
1. Growth case: growth per step above the larger of K's and D's by more than 0.001.
2. Lasting-wind run: peak or last temperature error above the larger of K's and D's, in the same run, by more than 0.1 K.
3. Either: the run breaks, is rejected or is not finite where K and D both finish.

**Also reported, without a flag:** the largest transient, the 40-step peak, the difference from D alone, and whether a lasting-wind run is valid by the existing validity rule.

**Settings.** P and B run with the one-pass limit on. K and D come from the earlier records where these exist, after at least one of each has been reproduced. Earlier K growth records have the limit off; they are used only if the limit does not act in the P, B and K runs with the limit on, otherwise K is run again with it on.
