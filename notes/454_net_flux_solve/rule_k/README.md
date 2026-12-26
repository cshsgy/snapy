# Rule K: scripts and run records

Evidence for the rule K parts of [PART2.md](../PART2.md) (sections 2, 3 and 6). Column tests on CPU, FP64. **No clouds, and not a snapy build of design A.**

**To check the figures without snapy:** `python tables.py` prints them from `records/`.

## Rules and names

| name | species | heat |
|---|---|---|
| `D` | old rule: donor cell on reversed and near-zero faces | same |
| `S` | reconstructed, on the net flux's upwind side | as `D` |
| `B` | as `S` | reconstructed on every face |
| `K` | as `S` | reconstructed on reversed and near-zero faces, the explicit flux's own elsewhere |

`LIM=1` turns the limit on the net flux on. Always set `RULE` and `LIM` in the commands below. The records were made before K with the limit became the default.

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

- Drift with the old rule, seeds 22 and 23, is in `../G_imp.log`.
- `em` is the harder case fixed in advance; nothing went short, so it is not a test. `ep` replaced it. `criteria.md` holds the criteria as saved before the limited runs, with that later addition marked.

## Changes since the runs

- `cases.py`: a fixed output path became the `OUT` variable. The other run scripts are as run.
- `../two.py`: new defaults, and K is refused without the closure (hence `NOCT=1`) or without the face states.
- Records: the parts of each set are merged and sorted, exact duplicates removed, and the per-solve list `j_log` dropped from `rest`. No value was changed.
- **Check on 2026-12-26 with these scripts:** 101 runs repeated, from every script and both limit settings. All 101 equal the records in every field except run time.

## Main fields

`G` growth per step, `tr` largest transient, `start` the start (`r` random, `T`, `u`, `v`, `p` one-variable kicks); `end`, `peak` contact temperature error in K; `min_y` or `ms` lowest mass fraction; `short_stage`, `short_step` or `sh`, `ss` cells below -1e-14 of the density. In `dg`: `rev` reversed faces, `zero` near-zero faces, `rev_dH_K` largest heat difference of a reversed face from the donor cell in K, `lim_cells` limited cells, `j_zero` and `j_rev` the same two face counts at the composition jump only.

`LEFT_OUT.txt` lists files that were not added, with their SHA-256.
