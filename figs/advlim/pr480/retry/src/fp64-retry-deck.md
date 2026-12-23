# A Python deck that triggers FP64 retry columns (chengcli/snapy #480)

Measured on CPU at `386c65a37b5614f5a148531ba709af950930e415`, compared with `6da3c4f010f3ac762d2070fc83c06e2d144e5d6d`. Nothing here was run on CUDA. All code lines are at `386c65a3`.

## Answer

1. **Retries can be reached from Python** with no source change. The deck below retries 2,677 of 8,640 column solves in 10 steps. No step is redone, and the output is finite.
2. **`cuda-graph` with the filter on and FP64 retries is not a supported combination at this commit.** FP32 solves are refused on the sphere, and filter-on graph capture is refused on Cartesian grids. So no configuration replays a filter-on graph that contains the retry choice.
3. **What Sihe can test on CUDA:**
   - filter on, eager: kept factors together with retries;
   - filter off, eager against `cuda-graph`: replay of the retry choice, without kept factors.

## 1. How the earlier CPU tests got retries

| Test | Precision | How the columns failed | Route |
|---|---|---|---|
| Cartesian comparison with `6da3c4f0` | FP64 state, FP32 solve | the 12 x 12 x 26 resting box (`tests/test_acoustic_filter_rest.py:45`, `make_mesh`) with `implicit-precision: float32` and steps of 2e4 to 2e5 s | Python, no code change |
| `second_solve_on_kept_factors_equals_a_rebuild` | FP32 and FP64 solves | infinity written into one column of each right-hand side (`tests/test_lu_failure.cpp:631-637`) | C++ test calling `forward_stage` directly |
| `fp64_retry_solves_the_failed_column_only` | FP32 solve | NaN written into one column's gamma (`tests/test_lu_failure.cpp:447-452`) | C++ test |

The earlier Python runs are a poor deck for Sihe. The box normally steps at about 859 s and had no retry at 859, 3,000 or 10,000 s. One step of 1e5 s was accepted, with 576 retries. All the two-step runs from 2e4 to 2e5 s ended with a rejected step (redo 1). Retries there often took all 144 columns at once.

`tests/test_fp32_implicit.py:58-61` also reaches a retry from Python, with one column, no gravity and a step of 1e9 s.

## 2. Where an FP32 solve, and so a retry, can occur

**Only on Cartesian grids with ideal-moist** (`src/hydro/hydro.cpp:606-610`):

```cpp
bool solve_float = row.compute != row.storage;
TORCH_CHECK(
    !solve_float || (options->eos()->type() == "ideal-moist" &&
                     pmb->pcoord->options->type() == "cartesian"),
    "FP32 vertical implicit correction requires Cartesian ideal-moist");
```

The retry runs only `if (solve_float && options->icorr()->fallback_fp64())` (`hydro.cpp:638`).

On the sphere, FP32 perturbation storage with `implicit-precision: auto` is widened to an FP64 solve (`src/mesh/meshblock.cpp:45-47`). I ran one step of the six-panel test deck, scheme 9, filter on, CPU:

| dynamics precision | perturbation storage | implicit-precision | Result |
|---|---|---|---|
| float32 | yes | auto | runs, **FP64 solve**, 0 retries on every panel |
| float64 | yes or no | auto | runs, FP64 solve, 0 retries |
| float32 | no | auto | refused with the message above |
| float32 | yes | float32 | refused |
| float64 | yes or no | float32 | refused |

So a spherical keyon32 arm that runs must report 0 retries.

**Filter-on graph capture needs the sphere** (`src/mesh/stage_executor.cpp:665-667`):

```cpp
if (hydro->acoustic_filter() &&
    (!cubed_sphere || pmb->_playout->has_process_group()))
  why.push_back("acoustic-filter capture requires a local cubed sphere");
```

With `execution-strict: true` the run stops with that reason (`stage_executor.cpp:851-874`). Without it, the stages run eager with only a warning (`stage_executor.cpp:172-179`). A filter-on Cartesian "cuda-graph" run would then equal eager because it **is** eager. Check `execution_report()` before trusting such a comparison.

## 3. The deck

The box is 12 x 12 x 26 cells of 1 cm (1.25 mm in the vertical), with sound waves of 1 % in pressure. Density and pressure are multiplied by 1e31. For this dry ideal gas that leaves the FP64 dynamics unchanged apart from round-off, but numbers in the FP32 solve pass its limit of 3.4e38 where the wave is strong. This is a test of the code path, not a physical case.

- Both solves of a stage use the same matrix on a Cartesian grid. A failure from the right-hand side can still hit only one of them, and that happens here.
- **The counter does not separate the two solves.** `hydro.icorr`'s `fp64_fallbacks` adds up every retry (`implicit_hydro.cpp:305-307`), and both solves call it (`hydro.cpp:644`).
- `--split` separates them. It copies the state into a filter-off twin before each stage and repeats the first solve there. The second count is the total minus the first.

## 4. CPU results, filter on, eager

Retried columns out of 144 per solve, as (first solve, second solve):

| Step | Stage 1 | Stage 2 | Stage 3 | Total |
|---|---|---|---|---|
| 1 | 143, 116 | 144, 140 | 142, 120 | 805 |
| 2 | 133, 108 | 144, 132 | 136, 100 | 753 |
| 3 | 118, 35 | 137, 129 | 100, 16 | 535 |
| 4 | 66, 1 | 128, 115 | 56, 1 | 367 |
| 5 | 44, 0 | 77, 44 | 22, 1 | 188 |
| 6 | 5, 0 | 18, 3 | 0, 0 | 26 |
| 7 | 0, 0 | 3, 0 | 0, 0 | 3 |
| 8-10 | 0, 0 | 0, 0 | 0, 0 | 0 |

- **Different sets:** 561 columns were retried only in the first solve, 6 only in the second, and 1,055 in both. I logged the retried columns directly, by intercepting the counter call at run time with no source change. The log agrees with every `--split` count.
- **Against `6da3c4f0`:** counts are equal, and `hydro_u` after all 10 steps is bitwise equal (0 of 518,400 values differ).
- **`--split` changes nothing:** `hydro_u` is bitwise equal with and without it.
- **Controls:** with `--scale 1` there are 0 retries. With `--no-fallback` the first step is rejected (redo 1), so the retry is what lets the run continue.
- **Filter off, `--cfl 0.5`:** 3,007 of 4,320 solves are retried, and every one of the 30 stages has some (139, 140, 135 in step 1; 28, 86, 31 in step 10).

## 5. What to run on CUDA

Not run by me. `--device cuda` moves the run to the card. `--execution` sets `integration/execution`, and `--strict` sets `integration/execution-strict`.

```bash
# A. kept factors with retries, filter on: must run eager
python fp64_retry_deck.py --device cuda --split --out on_reuse.pt     # at 386c65a3
python fp64_retry_deck.py --device cuda --split --out on_base.pt      # at 6da3c4f0
python fp64_retry_deck.py --compare on_base.pt on_reuse.pt

# B. replay of the retry choice, filter off
python fp64_retry_deck.py --device cuda --filter-off --cfl 0.5 --out off_eager.pt
python fp64_retry_deck.py --device cuda --filter-off --cfl 0.5 --execution cuda-graph --strict --out off_graph.pt
python fp64_retry_deck.py --compare off_eager.pt off_graph.pt

# C. confirms the refusal: should stop with "acoustic-filter capture requires a local cubed sphere"
python fp64_retry_deck.py --device cuda --execution cuda-graph --strict
```

- In B, check that the graph run reports `eager` 0 and `replays` above 0, and that the counts are not zero.
- Use `--split` only in eager runs.
- CUDA counts may differ from the CPU table, because a column close to the FP32 limit can fall on either side. Compare CUDA with CUDA.

**If filter-on replay with retries must be covered:** that needs a source change, because one of the two refusals above would have to be lifted. A test alone cannot reach it, and neither can a user's run.

## 6. Not checked

- Anything on CUDA, including whether B captures. On CPU its only listed reasons to run eager are the missing CUDA device and build.
- Sphere runs beyond one step, or with more than one block per panel.
- The arm64 question.

Versions: Python 3.11.13, torch 2.10.0+cu126, kintera 2.7.8, pyharp 2.9.0, g++ 13.3.1, x86-64, 2 threads. Both snapy builds are source builds. #480's head is `d6b96c86e95a9ee850a68c816764381d0f14e850`, which differs from `386c65a3` only in `docs/user_guide/acoustic_filter.rst`.

## 7. Full script (the config is inside)

Save as `fp64_retry_deck.py`. It needs only snapy, torch and PyYAML.

```python
#!/usr/bin/env python3
"""FP32 column solves that overflow, so FP64 solves those columns again.

A 12 x 12 x 26 periodic box of 1 cm cells holds sound waves (1 % in pressure).
Density and pressure are multiplied by SCALE. That leaves the FP64 dynamics
as they are, but the FP32 solve's right-hand side, du/dt, passes 3.4e38 in
the columns where the wave is strong. The waves move and decay, so the failed
columns change from stage to stage. A failure in the right-hand side can hit
one of a stage's two solves and not the other.

  python fp64_retry_deck.py --out a.pt                        # CPU, eager
  python fp64_retry_deck.py --device cuda --out b.pt
  python fp64_retry_deck.py --compare a.pt b.pt
"""

import argparse
import hashlib
import os
import tempfile

import torch
import yaml

N, NZ, DX, DZ, T0, AMP, RD, GRAV = 12, 26, 0.01, 0.00125, 250.0, 0.01, 287.0, 9.80616


def config(a, acoustic):
    sides = ("x2-inner", "x2-outer", "x3-inner", "x3-outer")
    weno = {"type": "weno5", "scale": False, "shock": False}
    return {
        "reference-state": {"Tref": 0.0, "Pref": 1.0e5},
        "species": [
            {
                "name": "dry",  # R = 287 J/(kg K)
                "composition": {"O": 0.4200039819342909, "N": 1.560014790041652, "Ar": 0.01},
                "cv_R": 2.5,
            }
        ],
        "geometry": {
            "type": "cartesian",
            "bounds": {
                "x1min": 0.0, "x1max": NZ * DZ,
                "x2min": 0.0, "x2max": N * DX,
                "x3min": 0.0, "x3max": N * DX,
            },
            "cells": {"nx1": NZ, "nx2": N, "nx3": N, "nghost": 3},
        },
        "distribute": {"layout": "slab", "verbose": False},
        "dynamics": {
            "precision": "float64",
            "acoustic-filter": acoustic,
            "equation-of-state": {"type": "ideal-moist", "limiter": False},
            "reconstruct": {"vertical": weno, "horizontal": dict(weno)},
            "riemann-solver": {"type": "hllc"},
        },
        "boundary-condition": {
            "external": {"x1-inner": "reflecting", "x1-outer": "reflecting"}
            | {s: "periodic" for s in sides}
        },
        "integration": {
            "type": "rk3",
            "cfl": a.cfl,
            "implicit-scheme": 9,
            "implicit-precision": "float32",
            "implicit-fallback-fp64": not a.no_fallback,
            "ncycle_out": 0,
            "execution": a.execution,
            "execution-strict": a.strict,
        },
        "forcing": {"const-gravity": {"grav1": -GRAV}},
    }


def start(a, acoustic):
    from snapy import Mesh, MeshOptions, kIDN, kIPR

    os.environ.update(DEVICE=a.device, DEVICE_ID="0")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(config(a, acoustic), f)
        f.flush()
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    block = mesh.blocks[0]
    block.to(torch.device(a.device))
    # build the state on the CPU, so that every device starts from equal bits
    z = block.module("coord").buffer("x1v").double().cpu()
    gen = torch.Generator().manual_seed(0)
    w = torch.zeros(block.module("hydro").buffer("D").shape, dtype=torch.float64)
    noise = torch.randn(w[0].shape[:2], generator=gen, dtype=torch.float64)[..., None]
    q = 1.0 + AMP * noise * torch.cos(torch.pi * z / (NZ * DZ))
    p = a.scale * 1.0e5 * torch.exp(-GRAV * z / (RD * T0))
    w[kIPR] = p * q
    w[kIDN] = p * q ** (1.0 / 1.4) / (RD * T0)
    state, _ = mesh.initialize([{"hydro_w": w.to(a.device)}])
    return mesh, state


def retried(mesh):
    """columns solved again in FP64 since the start, both solves together"""
    return int(mesh.blocks[0].module("hydro.icorr").buffer("fp64_fallbacks"))


def copy_into(mesh, state, other, other_state):
    """give the filter-off twin the state in the middle of a step"""
    mine = dict(mesh.blocks[0].named_buffers())
    for name, t in other.blocks[0].named_buffers():
        if name in mine and mine[name].shape == t.shape and t.numel():
            t.copy_(mine[name])
    for name, t in state[0].items():
        other_state[0][name].copy_(t)


def run(a):
    import snapy

    mesh, state = start(a, not a.filter_off)
    twin, twin_state = start(a, False) if a.split else (None, None)
    print("torch", torch.__version__, "device", a.device, "execution", a.execution,
          "filter", not a.filter_off, "scale", a.scale)
    cap = mesh.blocks[0].execution_capability(state[0])
    print("reasons to run eager:", cap["eager_reasons"] or "none")
    frames, counts = [], []
    for step in range(1, a.steps + 1):
        dt = float(mesh.max_time_step(state))
        mesh.set_cycle(step)
        row = []
        for stage in range(3):
            first = None
            if a.split:  # the filter comes after the first solve, so a twin
                # without it repeats that solve alone
                copy_into(mesh, state, twin, twin_state)
                twin.set_cycle(step)
                before = retried(twin)
                twin.forward(twin_state, dt, stage)
                first = retried(twin) - before
            before = retried(mesh)
            mesh.forward(state, dt, stage)
            total = retried(mesh) - before
            row.append(total if first is None else (first, total - first))
        redo = mesh.check_redo(state)
        u = state[0]["hydro_u"].detach().cpu().clone()
        frames.append(u)
        counts.append(row)
        print(f"step {step} dt {dt:.17g} redo {redo} finite {bool(torch.isfinite(u).all())} "
              f"{'(first, second)' if a.split else 'retried'} per stage {row} "
              f"sha256 {hashlib.sha256(u.numpy().tobytes()).hexdigest()[:16]}")
        if redo:
            break
    print("retried columns in total", retried(mesh), "of", a.steps * 3 * (1 if a.filter_off else 2) * N * N)
    print("execution report", dict(mesh.execution_report()))
    if a.out:
        torch.save({"u": torch.stack(frames), "counts": counts}, a.out)


def compare(x, y):
    x, y = torch.load(x), torch.load(y)
    u, v = x["u"], y["u"]
    print("counts equal", x["counts"] == y["counts"], "| values", u.numel(),
          "| different", int(u.ne(v).sum()), "| largest difference over variable maximum",
          [f"{float((u - v)[:, i].abs().max() / u[:, i].abs().max().clamp_min(1e-300)):.1e}"
           for i in range(u.shape[1])])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--execution", default="eager", choices=["eager", "cuda-graph"])
    p.add_argument("--strict", action="store_true", help="fail if a stage cannot be captured")
    p.add_argument("--filter-off", action="store_true")
    p.add_argument("--no-fallback", action="store_true", help="switch the FP64 retry off")
    p.add_argument("--split", action="store_true", help="count the two solves separately")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--scale", type=float, default=1.0e31)
    p.add_argument("--cfl", type=float, default=1.5)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    torch.set_num_threads(2)
    compare(*a.compare) if a.compare else run(a)
```
