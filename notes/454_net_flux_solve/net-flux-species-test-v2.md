# Net-flux species transport in the column solve: test patch, version 2

[net-flux-species-test-v2.patch](net-flux-species-test-v2.patch) is by **Tianhao**, published here unchanged with their permission. **It is a test prototype, not for merging.**

- **SHA-256 of the patch file:** `e69e861a052c351e80c409c16187a6a5571808bbc7c11e3260a2f9a6e783bf1c`
- **Base:** chengcli/snapy main `5c9370f02d5034fec7521b1c0c0f11aec6ca56de`
- **Replaces version 1** (SHA-256 starting `0b2e998d`). Version 1 counted the stage's earlier increment twice in #480's second solve. Do not use version 1 with #480 on.
- **Known limit:** a cell can still end short of a species after the third pass. Main's limiter then repairs it.
- **Not covered:** passive tracers, heat, open x1 ends.
- **Refused:** sedimentation and immersed solids.
- **Results:** numbers obtained with this patch are reported by Tianhao. I have not rerun them.

The switches are described at the top of the patch file. This is separate from design A in [PART2.md](PART2.md), which is not in snapy.
