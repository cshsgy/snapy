# #470 fix: CUDA cost on the JW06 C48 deck (2026-12-23)

Commits timed: main 4d51ee2340d0e84471aa6226a4fa0db24885184c, fix e42170d795fa404c6c2ddf120887423f76e4e820,
#450 9caccf4fa2e7a139af039d00db18bad6493f5c12, fix on #450 bb9a16301c39e940d0f7935672fdc0c6286fc0f1.
Deck: JW06 C48, FP64 total state, implicit scheme 9, restart from the day-9 state of the 2.48x run, one simulated
day, no dumps inside the timed loop, one L40S, OMP 4, host shared with other users (load 12-24). Three repeats
per case; time per step from steps.csv with the first five steps dropped. See results.txt for the table and
ratios; runs/<case>_r<n>/ for each run's summary.json and per-step log; prof/<pkg>/prof.json and prof/<pkg>.top.txt
for the torch-profiler kernel breakdown (20 filtered steps after 5 warm-up). Scripts take the workspace root from
the WS environment variable; the driver is aam/jw06trial/run_jw06_trial.py from the figs/jw06earth tooling.
