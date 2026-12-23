# lane-4 gates at the revert head 138f74f991b47b7ffe1ac7147d79e92575bf5ac5

Code tree 3d9211e768e3a1cabcfd0eebe19c3b56fe604380 == (a) 4a81816bd06f6b0931576c83a90c89a84b394543 (JiachenLiu-Atmos/snapy lane4/fp32-tracer-proposal).
Builds: CPU NETCDF=ON, CUDA sm_89 NETCDF=OFF (kintera 2.7.4). 100 steps per arm.

- results/first_pass: my v3 driver (figs/lane4/gates_l4.py, sha256 0b301025...) on the three moist arms, CPU + CUDA x2. summary.md has the table.
- results/rule: Jiachen's gates_l4_rule.py (JiachenLiu-Atmos/snapy lane4/gate2-rule-driver 728e28a857f40cb49daa0f638e88d48a013a09b9, sha256 5957d6c6acc30d91eea20dec7950c74f3f9b3e19eef7894c2768801e45d5d38b; copy in driver/) on the moist arms (CPU + CUDA x2), his dry arms (CPU + CUDA), and injected-eps keyon32 on CPU. rule_summary.md has the tables. moist_run3_mislabelled/ holds the three CUDA runs that a script slip ran without --dry (moist run3, identical to run1/run2).
- driver/: the rule driver, its diff against v3 (applies exactly), and Jiachen's dry decks (decks_dry_jiachen/).
- scripts/: the chain and rule-pass scripts with the workspace path replaced by $WS.
