# Face rules of design A: scripts and run records

Evidence for the face-rule parts of [PART2.md](../PART2.md) (sections 2, 3 and 6). Column tests on CPU, FP64. **No clouds, and not a snapy build of design A.** The directory keeps its first name; rule K itself is withdrawn.

**To check the figures without snapy:** `python tables_d.py` prints those of the old rule, `tables_dl.py` those of its runs with the limit on smooth profiles and in the lasting wind, of its timing and of limit 6, `tables.py`, `tables_p.py` and `tables_pb.py` the others.

## Rules and names

| name | species | heat | status |
|---|---|---|---|
| `D` | **old rule**: the explicit flux's own; donor cell on reversed and near-zero faces | same | **PROVISIONAL**, accepted by Xi with conditions; the final choice is Cheng's |
| `K` | reconstructed, on the net flux's upwind side | reconstructed on reversed and near-zero faces, the explicit flux's own elsewhere | **WITHDRAWN** |
| `B` | as `K` | reconstructed on every face | tested, not chosen |
| `P` | reconstructed on reversed and near-zero faces, the explicit flux's own `A_n/A` elsewhere | as `K` | tested, not chosen |
| `S` | as `K` | as `D` | diagnosis only |

- **The old rule uses donor-cell values on reversed and near-zero faces, not the reconstructed values Xi first asked for.** The old rule alone is not shown to fix #496, which stays open. Its known misses are in PART2.md, section 2.
- **Rule K is withdrawn** because it pairs heat and species from two different fluxes where snapy's explicit limiter cut a gas: 58.5 K in a whole run.
- **Defaults of `../two.py`, `../netflux.py` and `../bench.cpp`:** `RULE=D` without the limit, which gives the results of `a9122e033beabffd78882fa0acf676d84b555027`. **Design A needs the closure on and the one-pass limit on the net flux on. The default is no limit: set `LIM=1`** (`D_LIM=1` in `wind_rules.py`). With the other rules the limit is on by default. Always set `RULE` and `LIM` in the commands below.
- `criteria_p.md` was saved before P's first run (SHA-256 `56d679bc628bfe1e3daaac8da6d0ee3285f21d60866c796975c90a103fa7fa16`), `criteria_pb.md` before the runs of P and B with the closure off and in a lasting wind (SHA-256 `f83a0e7900ae41ffa0d657817a6b53ed16fdb83ad1759ebe2598e1ee0cab85ad`). Both are unchanged and still say "proposed". `criteria_dl.md` was saved before the old rule's runs with the limit on smooth profiles and in the lasting wind (SHA-256 `eee24fb9c9e0d4129453f42745fb50e3895a5b9ac52ce0b4682adcf6749e0e69`).
- The growth records in `records_p/` made for K, B and P, and all records in `records_pb/`, leave out the per-solve diagnostics.

## Set-up

Build cshsgy/snapy `27ee739dab9da0d711c320705b80c9af6f6faf0b` with `../diag3.patch`, on CPU. In this directory:

    export PYTHONPATH=<install>:.. TESTS=<snapy source>/tests
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

The solve itself is `../two.py`. The first number after a script name is the number of processes. `python same.py <output>` compares a rerun with the records, field by field.

## Commands

| record | command |
|---|---|
| `growth_closure_on_filter_on` | `CT=1 LIM=0 RULE=D\|B\|K python fpart.py 5 out.jl -10 110,150,200,250 .65,.8,.9 1 1e-4` |
| `growth_closure_on_filter_off` | `CT=1 LIM=0 RULE=D\|B\|K python fpart.py 5 out.jl -10 110,150,200,250 .65,.8,.9 0 1e-3` |
| `growth_closure_off_filter_on` | `CT=0 NOCT=1 LIM=0 RULE=D\|B\|K python fpart.py 5 out.jl -10 110,150,200,250 .65,.8,.9 1 1e-4` |
| `growth_closure_off_filter_off` | `CT=0 NOCT=1 LIM=0 RULE=D\|B\|K python fpart.py 5 out.jl 0,-10 110,150,200,250 .65,.8,.9 0 1e-3` |
| `growth_limit_dry` | `YU=0 CT=1 LIM=0\|1 RULE=K python fpart.py 4 out.jl -10 110,250 .8 1 1e-4` |
| `growth_limit_closure_on` | `CT=1 LIM=1 RULE=K python fpart.py 4 out.jl -10 110,250 .65,.9 1 1e-4` |
| `growth_limit_closure_off` | `CT=0 NOCT=1 LIM=1 RULE=K python fpart.py 4 out.jl -10 250 .9 1 1e-4` |
| `cases`: moving, rest, drift | `LIM=0 RULE=D\|B\|K python cases.py 5 out.jl jobs.txt` (`LIM=1` for K); `LIM=0 RULE=B\|K ... more.txt` |
| `cases`: strong noise, dry gas | `LIM=0 RULE=D\|B\|K python cases.py 5 out.jl nz.txt`, then `dry.txt` (`LIM=1` for K) |
| `cases`: nearly empty layer | `LIM=0 RULE=D\|B\|K python cases.py 2 out.jl ep.txt` (`LIM=1` for K); `LIM=0\|1 RULE=K ... em.txt` |
| `filter_dry` | `LIM=0\|1 RULE=K python filt2d.py 4 out.jl 110:1:5 250:1:5 110:2:5 250:2:5` |
| `rest` | `JUMP=1 LIM=0 RULE=D\|S\|B\|K python jrun.py 2 out.jl cases rest.txt` (`LIM=1` for K) |
| `rest_growth_closure_on` | `JUMP=1 CT=1 LIM=0 RULE=D\|S\|B\|K python jrun.py 4 out.jl fpart -10 110,250 .65,.9 1 1e-4` (`LIM=1` for K) |
| `rest_growth_closure_off` | `JUMP=1 CT=0 NOCT=1 LIM=0 RULE=D\|S\|B\|K python jrun.py 4 out.jl fpart -10 250 .9 1 1e-4` (`LIM=1` for K) |
| one pass of the limit on random columns | `python onepass.py` (numpy only) |
| `leftover.jsonl` (this directory): withdrawn measure of the heat left by the limit | `python leftover.py 4 out.jl leftover_out.jl` |
| `records_p/limit`, `contacts`, `growth_on`, `growth_off`: rules P, K, B and the old rule, limit on | `INST=<install> python rule_runs.py 8 out.jl PKBD limit` (then `PKBD contacts`, `PKB growth_off`, `PKB growth_on`) |
| `records_p/cause`: which faces make P differ from the old rule | `INST=<install> python cause_p.py 7 out.jl em:20:110 em:20:27.5` |
| figures and verdicts for rule P in PART2.md, without snapy | `python tables_p.py` |
| `records_p/old_rule_no_limit`: over dry gas with the filter, and the windy layer | `LIM=0 RULE=D python filt2d.py 4 out.jl 110:1:5 110:2:5 250:1:5 250:2:5`, then `LIM=0 RULE=D python cases.py 2 out.jl em.txt` |
| `records_p/growth_old_rule_limit`: the old rule with the limit, 48 starts | `CT=1 LIM=1 RULE=D python fpart.py 4 out.jl -10 110,250 .65,.9 1 1e-4` |
| figures of the old rule in PART2.md, without snapy | `python tables_d.py` |
| `records_pb/growth_off_on`: closure off, filter on | `CT=0 NOCT=1 LIM=1 RULE=P\|B\|K python fpart.py 8 out.jl -10 110,150,200,250 .65,.8,.9 1 1e-4` |
| `records_pb/growth_off_off`: closure off, filter off | `CT=0 NOCT=1 LIM=1 RULE=P\|B\|K python fpart.py 8 out.jl 0,-10 110,150,200,250 .65,.8,.9 0 1e-3` |
| `records_pb/wind`: lasting wind, 81 runs of A per rule | `python wind_rules.py 8 out.jl PBKD all` |
| `records_pb/limit_counts`: where the limit acts | `python limit_counts.py 8 out.jl PBKD` |
| figures and flags for these four in PART2.md, without snapy | `python tables_pb.py` |
| `records_dl/wind_control`, `records_dl/wind`: the old rule with the limit in the lasting wind | `D_LIM=1 python wind_rules.py 4 out.jsonl D control`, then `D_LIM=1 python wind_rules.py 4 out.jsonl D all` |
| `records_dl/smooth`: the old rule with the limit on smooth profiles, 240 runs | in `smooth_limit/`: `LIM=1 python order.py outdir 4 <jobs>`, jobs as in the `job` field |
| `records_dl/gravity.log`: the same with gravity, reported and not scored | in `smooth_limit/`: `LIM=1 python grav.py 4` |
| `records_dl/timing.txt`: input, variant (`off2`, `on2`: identical copies), round, today's assemble, solve and transfer, all of A, us; last, whether the limit acted | `bench bench_rest.bin D 0`, `D 1` in turn; inputs from `python ../bench.py` |
| `records_kernel/limit_kernel.txt`: tests K1 to K7 of the limit alone, on the limit code of `../two.py`, `../netflux.py` and `../bench.cpp` | `RULE=D python limit_kernel.py` (needs `g++`; about 10 s) |
| figures of these, of the timing and of limit 6 in PART2.md, without snapy | `python tables_dl.py` |

- **Smooth profiles use another build:** cshsgy/snapy `bede14e9930a65ac6919b5128e00b9555191436a` with the recording buffers, as in the [gate 0 test](https://github.com/jihenghu/snapy/blob/976f10af5bddff72af72983d7ad758aa8bd7b9d0/notes/454-gate0-smooth-cost/README.md). `smooth_limit/` holds that test's scripts with the limit added. `smooth.check()` compares its sparse solve with `../two.py`: at most 4.6e-13 relative, also where the limit acts. `records_dl/smooth.jsonl` gives, for each run, where the limit acts, whether the final state equals the saved one, and that state's SHA-256; the states are not here. The score is made with that test's `score.py` and its output is the same file, byte for byte.
- `limit6/`: `limit6-cuts-and-signs.md` and `limit6-signed-all-cases.csv` as they were made (SHA-256 `12add137bcd0f4759b9f4c8953151bb47d6a3ee9e0cf87624b3e376fe0cb9155` and `ecafae072ab2e206e7b788ffdfe8144cadce04e5e37d7cdcb687a10b4b058627`). `limit6-cut-cases-corrected.md` (SHA-256 `1b27f154766c5468989fc2c915e890324bc6faaeb4dd75fefbf81db74126646b`) replaces the first table, whose step-end values of the windy thin layer were wrong; its top lists the changes.
- `limit_kernel.py`: pass criteria in `criteria_kernel.md`, saved before the first run (SHA-256 `f84b5b6717bd3f367b883105d54ee8f10c0ef509fde994124366d0c8c0349897`). The case names there and in the output are a, b1, b2, c1 to c3, d1, d2 and e. In PART2.md, K1 is a, K2 is b1, K3 is c1 and c2, K4 is d1, K5 is e, K6 is c3 and K7 is d2. Case b2 is described in the text there.
- `leftover_heat/`: heat left by the limit, bound and measured, and the variant that is not adopted. Report (SHA-256 `16b81041862d71979f479bd6671f63bf034411c6bed7683f6dc7685e43563ba0`) and its rule, saved before the runs (`91da238cf6b8381614772698d0311035301b826b9d39e68af673c4c7421ae003`), both as they were made. The run files and scripts are not here.
- `peak_error/`: why the 0.95/0.05 contacts at +40 m/s have peak errors of 8.5 and 11.0 K. Report (SHA-256 `1407eb5039dc0ac748710cd125fa3122e8b1553795ccc3c0a848e49b2f4d40fd`), plan saved before the runs (`08e2b6544733cb073589d97b92fc042272d5aadcded96284b7aecfe3fc83d3d2`) and addendum (`7b6a37035ab337e7c299b28d4844a2aea22f4419c1c940b2897a67931ccb17f2`). The run files and scripts are not here.
- Drift with the old rule, seeds 22 and 23, is in `../G_imp.log`.
- `em` is the harder case fixed in advance; nothing went short, so it is not a test. `ep` replaced it. `criteria.md` holds the criteria as saved before the limited runs, with that later addition marked.

## Changes since the runs

- `cases.py`: a fixed output path became the `OUT` variable. The other run scripts are as run.
- `../two.py`: rules other than `D` are refused without the closure (hence `NOCT=1`) or without the face states. The default was `K` with the limit from `3ebe3f587d7534c788f71eb0987160950b5fbadb` to `a3a8ee4b5c612a94611080d1b3bfb947db5dcbcc`. It is the old rule again.
- Records: the parts of each set are merged and sorted, exact duplicates removed, and the per-solve list `j_log` dropped from `rest`. No value was changed.
- **Check on 2026-12-26 with these scripts:** 101 runs repeated, from every script and both limit settings. All 101 equal the records in every field except run time.
- **Check of the restored default, 2026-12-26,** with neither `RULE` nor `LIM` set. All agree with the saved old-rule results: three drift runs (`../G_imp.log`) and three runs in `records/cases.jsonl` in every field but run time; three moving contacts without the closure (`../results2.txt`: 3.6050, 95.9819 and 9.6410 K) and growth at 0.80, 110 s, both gravities (`../results.csv`) in every printed digit. `../bench.cpp` agrees with the column solve to 3.3e-13.

## Not in this directory

Used in PART2.md, section 2. SHA-256:

| what | SHA-256 |
|---|---|
| table of the 38 cases with a cut, before the correction of its step-end values | `2466810da1d35d2212e6892ef407dc21a15a003e74cd51344284313dc8da1b4b` |
| rule of the limit 6 test, saved before the runs | `4c3ace2100dc73ac23811de77cf4a23786de8b95399f07a09bfe4be2b6f82076` |

## Main fields

`G` growth per step, `tr` largest transient, `start` the start (`r` random, `T`, `u`, `v`, `p` one-variable kicks); `end`, `peak` contact temperature error in K; `min_y` or `ms` lowest mass fraction; `short_stage`, `short_step` or `sh`, `ss` cells below -1e-14 of the density. In `dg`: `rev` reversed faces, `zero` near-zero faces, `rev_dH_K` largest heat difference of a reversed face from the donor cell in K, `lim_cells` limited cells, `j_zero` and `j_rev` the same two face counts at the composition jump only.

`LEFT_OUT.txt` lists files that were not added, with their SHA-256.
