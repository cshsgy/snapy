# #479 pre-fix extras at caab0612 (head) vs main 29df4491, L40S idle (nothing else on the card or host)

## 1. Six-panel sphere, head and main alternating, ms per step after warm-up (captures / replays / graphs in brackets)

| arm | 10 steps head | 10 steps main | 50 steps head r1 r2 r3 (mean ± spread) | 50 steps main r1 r2 r3 (mean ± spread) |
|---|---|---|---|---|
| keyon32 | 997.2 [180/180/18] | 53.8 [18/180/18] | 1722.5 (1722.5 ± 0.0) [captures 900] | 64.8 (64.8 ± 0.0) [captures 18] |
| keyon64 | 48.7 [18/180/18] | 33.6 [18/180/18] | 64.9 84.4 85.4 (78.2 ± 10.2) [captures 18] | 89.2 79.5 78.8 (82.5 ± 5.2) [captures 18] |
| keyoff64 | 59.4 [18/180/18] | 51.0 [18/180/18] | 79.5 74.8 85.1 (79.8 ± 5.1) [captures 18] | 75.1 74.5 80.4 (76.7 ± 2.9) [captures 18] |
| keyon32tr32 | 34.5 [18/180/18] | 46.6 [18/180/18] | 92.0 76.0 73.2 (80.4 ± 9.4) [captures 18] | 95.8 75.6 85.8 (85.7 ± 10.1) [captures 18] |

## 2. Straka single block, 20 steps, head and main alternating

| arm | head ms/step [captures/replays/graphs] | main |
|---|---|---|
| keyon64 | 4.8 [3/60/3] | 4.4 [3/60/3] |
| keyoff64 | 3.5 [3/60/3] | 3.6 [3/60/3] |
| keyon32tr32 | 3.6 [3/60/3] | 6.0 [3/60/3] |
| keyon32 | 126.8 [60/60/3] | 3.9 [3/60/3] |

## 3. Rest step-1 change: where (zero-departure rest, 5 steps)

| run | full-array max rel | uniform row: ghost cells / owned cells changed / max rel owned / x1 of argmax | profile row: ghost / owned | hydro_u bits | scalar_s bits unchanged after step 1 |
|---|---|---|---|---|---|
| head_keyon32 | 1.143e-03 | 102 / 28 of 128 / 1.43e-16 / 4300 m | 60 / 0 | same | True |
| main_keyon32 | 1.143e-03 | 102 / 28 of 128 / 1.43e-16 / 4300 m | 60 / 0 | same | True |
| head_keyon32_cuda | 1.143e-03 | 96 / 24 of 128 / 1.43e-16 / 4300 m | 60 / 0 | same | True |
| head_keyon32tr32 | 1.143e-03 | 60 / 0 of 128 / 0.00e+00 / 100 m | 60 / 0 | same | True |
| main_keyon32tr32 | 1.143e-03 | 60 / 0 of 128 / 0.00e+00 / 100 m | 60 / 0 | same | True |

## 4. Saved caab0612 final states for the fix-head bitwise comparison (states/prefix, kept locally; sizes in bytes)

| file | bytes | deck sha256 (from the JSON) |
|---|---|---|
| gates_dry_keyoff64_cpu.pt | 24680 | d1815b7c0df753d0 |
| gates_dry_keyoff64_cuda.pt | 24689 | d1815b7c0df753d0 |
| gates_dry_keyon32_cpu.pt | 17055 | 5abdaa1dbe389fd7 |
| gates_dry_keyon32_cuda.pt | 17128 | 5abdaa1dbe389fd7 |
| gates_dry_keyon32tr32_cpu.pt | 14147 | 55b0d2170e19c2db |
| gates_dry_keyon32tr32_cuda.pt | 14156 | 55b0d2170e19c2db |
| gates_dry_keyon64_cpu.pt | 24607 | e9fed7ddc94288db |
| gates_dry_keyon64_cuda.pt | 24680 | e9fed7ddc94288db |
| gates_moist_keyoff64_cpu.pt | 30778 | b86d3148da84a73e |
| gates_moist_keyoff64_cuda.pt | 30787 | b86d3148da84a73e |
| gates_moist_keyon32_cpu.pt | 20209 | 56e52c5049450616 |
| gates_moist_keyon32_cuda.pt | 20218 | 56e52c5049450616 |
| gates_moist_keyon32tr32_cpu.pt | 17173 | 9e843eab7d909cff |
| gates_moist_keyon32tr32_cuda.pt | 17182 | 9e843eab7d909cff |
| gates_moist_keyon64_cpu.pt | 30769 | 219cce7027ed0e24 |
| gates_moist_keyon64_cuda.pt | 30778 | 219cce7027ed0e24 |
| seam_idle_head_keyoff64.pt | 3909677 | 433d3ff9581cba03 |
| seam_idle_head_keyon32.pt | 3096341 | 6d82e8185119eab5 |
| seam_idle_head_keyon32tr32.pt | 2771189 | d58987b11b25b717 |
| seam_idle_head_keyon64.pt | 3909653 | 7934f4d23abb8ecb |
| seam_idle_main_keyoff64.pt | 3909677 | 433d3ff9581cba03 |
| seam_idle_main_keyon32.pt | 3096341 | 6d82e8185119eab5 |
| seam_idle_main_keyon32tr32.pt | 2771189 | d58987b11b25b717 |
| seam_idle_main_keyon64.pt | 3909653 | 7934f4d23abb8ecb |
| straka_short_keyon32_cpu.pt | 2403220 | 8eba1534a81be9af |
| straka_short_keyon32_cuda.pt | 1706911 | 8eba1534a81be9af |
| straka_short_keyon32tr32_cpu.pt | 2403264 | fe78cc9e28302774 |
| straka_short_keyon32tr32_cuda.pt | 1706955 | fe78cc9e28302774 |
| straka_short_keyon64_cpu.pt | 2403220 | 1b9dc06ebc2d7057 |
| straka_short_keyon64_cuda.pt | 1706911 | 1b9dc06ebc2d7057 |
| straka_short_total64_cpu.pt | 2403220 | 029f17e9cc87ae32 |
| straka_short_total64_cuda.pt | 1706911 | 029f17e9cc87ae32 |
