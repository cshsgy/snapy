#!/usr/bin/env python3
"""Lane 5 (adios2 output), CANOE-108: the six-panel layout of the BP5 streams.

The shallow_splash_mesh6 deck (six panels, one process) runs two steps through
`type: adios2` (BP5). Every block rank must write its own stream,
`shallow_splash.out0.r<rank>.bp`, with the cell fields as global arrays
[x1, 6, x3, x2] and its block at (0, face, 0, 0), lon and lat as [6, x3, x2],
the stream attributes and an index file beside the stream; and
examples/adios2_reader.py must assemble every face from the six streams, each
face equal to that stream's own block.

    python tests/test_adios2_faces_python.py --build-dir <build> --build-type release

Skips (exit 125) without ADIOS2 in the build, the example binary, torchrun or
the adios2 Python bindings.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SKIP = 125
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]


def skip(why):
    print("SKIP:", why, flush=True)
    sys.exit(SKIP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--build-type", default="release")
    args = ap.parse_args()
    build = Path(args.build_dir).resolve()
    cfg_h = build / "configure.h"
    if not cfg_h.exists() or "#define ADIOS2OUTPUT" not in cfg_h.read_text():
        skip("the build has no ADIOS2 output (ADIOS2=OFF)")
    exe = build / "bin" / f"shallow_splash.{args.build_type}"
    if not exe.exists():
        skip(f"missing executable {exe} (BUILD_EXAMPLES=ON needed)")
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        skip("torchrun not found in PATH")
    try:
        import adios2  # noqa: F401
        import yaml
    except ImportError as exc:
        skip(f"python module missing: {exc}")
    sys.path.insert(0, str(ROOT / "examples"))
    import adios2_reader  # noqa: E402

    work = Path(tempfile.mkdtemp(prefix="adios2_faces_", dir=os.environ.get("TMPDIR", "/tmp")))
    cfg = yaml.safe_load((ROOT / "examples" / "shallow_splash_mesh6.yaml").read_text())
    cfg["integration"].update({"nlim": 2, "tlim": 1.0e30, "ncycle_out": 1})
    cfg["outputs"] = [{"type": "adios2", "dt": 1.0e-3, "variables": ["prim"]}]
    deck = work / "shallow_splash.yaml"
    deck.write_text(yaml.safe_dump(cfg))
    cmd = [torchrun, "--no-python", "--nproc-per-node=1", str(exe), str(deck)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=work, check=True)

    bps = sorted(glob.glob(str(work / "shallow_splash.out0.r*.bp")))
    bad = []
    if len(bps) != 6:
        bad.append(f"expected six rank streams, found {[Path(b).name for b in bps]}")
    blocks = {}
    for bp in bps:
        rank = int(Path(bp).name.split(".r")[1].split(".")[0])
        idx_path = bp[:-3] + ".index.json"
        if not os.path.exists(idx_path):
            bad.append(f"r{rank}: no index file {idx_path}")
            continue
        idx = json.load(open(idx_path))
        face = idx.get("face")
        with adios2.FileReader(bp) as f:
            av = f.available_variables()
            nsteps = int(av["time"]["AvailableStepsCount"])
            attrs = f.available_attributes()
            if attrs.get("layout", {}).get("Value", "").strip('"') != "cubed-sphere":
                bad.append(f"r{rank}: layout attribute {attrs.get('layout')}")
            for name, shape, start, count in (("rho", [1, 6, 48, 48], [0, face, 0, 0], [1, 1, 48, 48]),
                                              ("lon", [6, 48, 48], [face, 0, 0], [1, 48, 48]),
                                              ("lat", [6, 48, 48], [face, 0, 0], [1, 48, 48])):
                var = f.inquire_variable(name)
                if var is None:
                    bad.append(f"r{rank}: {name} missing"); continue
                if list(var.shape()) != shape:
                    bad.append(f"r{rank}: {name} shape {list(var.shape())} != {shape}")
                info = f.all_blocks_info(name)[nsteps - 1 if name == "rho" else 0]
                starts = {(b["Start"], b["Count"]) for b in info}
                want = (",".join(map(str, start)), ",".join(map(str, count)))
                if starts != {want}:
                    bad.append(f"r{rank}: {name} blocks {starts} != {want}")
                meta = idx["variables"].get(name)
                if meta != {"global_shape": shape, "start": start, "count": count}:
                    bad.append(f"r{rank}: index {name} {meta}")
                a = f"{name}/start"
                if a not in attrs or [int(x) for x in attrs[a]["Value"].strip("{} ").split(",")] != start:
                    bad.append(f"r{rank}: attribute {a} {attrs.get(a)}")
            # this stream's own block of rho at the last step
            var = f.inquire_variable("rho")
            var.set_step_selection([nsteps - 1, 1])
            var.set_selection([[0, face, 0, 0], [1, 1, 48, 48]])
            blocks[face] = np.asarray(f.read(var)).reshape(48, 48)
        print(f"r{rank}: face {face}, {nsteps} steps, layout/shape/blocks/index ok", flush=True)

    if not bad:
        run = adios2_reader.Run(str(work), "shallow_splash", "out0")
        if run.steps != 3 or len(run.blocks) != 6:
            bad.append(f"reader: steps {run.steps}, blocks {len(run.blocks)}")
        rho = run.read("rho")           # raises if any cell is written by no stream
        lon = run.read("lon")
        for face, blk in blocks.items():
            d = np.abs(rho[0, face] - blk).max()
            if d != 0.0:
                bad.append(f"reader: face {face} differs from its stream's block by {d:.3e}")
        if rho.shape != (1, 6, 48, 48) or lon.shape != (6, 48, 48):
            bad.append(f"reader shapes {rho.shape} {lon.shape}")
        if not np.isfinite(lon).all() or lon.min() < -2 * np.pi or lon.max() > 2 * np.pi:
            bad.append("reader: lon out of range")
        print(f"reader: rho {rho.shape} assembled from six streams, every face equal to its own block; "
              f"lon {lon.shape} in [{lon.min():.3f}, {lon.max():.3f}]", flush=True)
    for b in bad:
        print("FAIL", b, flush=True)
    if not bad:
        shutil.rmtree(work, ignore_errors=True)
        print("adios2 six-panel layout OK", flush=True)
    else:
        print("work dir kept:", work, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
