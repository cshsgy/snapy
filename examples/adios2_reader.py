#!/usr/bin/env python3
"""Read a SNAPy `adios2` output (BP5) written as one stream per block rank.

Every block rank writes `<basename>.<fileid>[.r<rank>].bp` and, beside it,
`<basename>.<fileid>[.r<rank>].index.json` with the block's face, its process and
local index, and for every variable the global shape, start and count the block
wrote. The ADIOS2 step is the time axis. This module lists the index files,
opens every rank stream and assembles a variable's global array from the
blocks:

    run = Run("out", "straka", "out1")
    run.steps                 # committed steps = the minimum over the rank streams
    run.time(step)            # the step's time
    rho = run.read("rho", step)   # [x1, x3, x2], or [x1, face, x3, x2] on the sphere
    lon = run.read("lon")         # [face, x3, x2] (written once, step 0)

A stream with fewer committed steps than a restart counter is refused by name
(`Run(..., counter=n)`), which is the reader-side half of the restart rule: the
writer truncates each stream to the restored counter and refuses a short store.

    python examples/adios2_reader.py <dir> <basename> <fileid> [variable]
"""
import glob
import json
import os
import sys

import numpy as np

try:
    import adios2  # the adios2 Python bindings of the ADIOS2 build SNAPy links
except ImportError as exc:  # pragma: no cover
    raise SystemExit("adios2_reader needs the adios2 Python bindings: " + str(exc))


class Run:
    def __init__(self, directory, basename, fileid, counter=None):
        pattern = os.path.join(directory, f"{basename}.{fileid}*.index.json")
        self.index_files = sorted(glob.glob(pattern))
        if not self.index_files:
            raise FileNotFoundError(f"no index file matches {pattern}")
        self.blocks = []
        for path in self.index_files:
            with open(path) as f:
                idx = json.load(f)
            stream = idx["stream"]
            if not os.path.isabs(stream):
                stream = os.path.join(directory, os.path.basename(stream))
            idx["_path"] = stream
            self.blocks.append(idx)
        self.layout = self.blocks[0]["layout"]
        self.precision = self.blocks[0]["precision"]
        self.dtype = np.float64 if self.precision == "float64" else np.float32
        for b in self.blocks:
            if b["layout"] != self.layout or b["precision"] != self.precision:
                raise ValueError(f"rank {b['rank']}: layout/precision differ from rank "
                                 f"{self.blocks[0]['rank']}")
        # committed steps: the minimum over the rank streams (a step is committed
        # when every stream has it)
        self._steps = {}
        for b in self.blocks:
            with adios2.FileReader(b["_path"]) as f:
                self._steps[b["rank"]] = int(f.available_variables()["time"]["AvailableStepsCount"])
        self.steps = min(self._steps.values())
        if counter is not None:
            short = [r for r, n in self._steps.items() if n < counter]
            if short:
                raise ValueError(
                    "short store: rank stream(s) " + ", ".join(str(r) for r in short) +
                    f" hold fewer than {counter} steps ({self._steps}); the restart file is ahead of the store")

    def variables(self):
        return sorted(self.blocks[0]["variables"])

    def global_shape(self, name):
        shape = self.blocks[0]["variables"][name]["global_shape"]
        if not shape:
            raise ValueError(f"{name} is block-local in this store (count only)")
        return tuple(shape)

    def time(self, step):
        with adios2.FileReader(self.blocks[0]["_path"]) as f:
            var = f.inquire_variable("time")
            var.set_step_selection([step, 1])
            return float(np.asarray(f.read(var)).ravel()[0])

    def read(self, name, step=None):
        """the global array of `name` at `step` (default: the last committed step;
        variables written once, like the coordinates and lon/lat, read at step 0)"""
        shape = self.global_shape(name)
        out = np.zeros(shape, dtype=self.dtype)
        filled = np.zeros(shape, dtype=bool)
        for b in self.blocks:
            meta = b["variables"][name]
            start, count = meta["start"], meta["count"]
            with adios2.FileReader(b["_path"]) as f:
                var = f.inquire_variable(name)
                if var is None:
                    raise KeyError(f"rank {b['rank']}: {name} is not in {b['_path']}")
                nst = var.steps()
                s = step
                if s is None:
                    s = min(nst, self.steps) - 1
                if s >= nst:
                    if nst == 1:
                        s = 0  # written once per stream (coordinates, lon/lat)
                    else:
                        raise IndexError(f"rank {b['rank']}: step {s} is beyond the {nst} steps of {name}")
                var.set_step_selection([s, 1])
                var.set_selection([start, count])
                data = np.asarray(f.read(var)).reshape(count)
            sl = tuple(slice(a, a + c) for a, c in zip(start, count))
            out[sl] = data
            filled[sl] = True
        if not filled.all():
            raise ValueError(f"{name}: {int((~filled).sum())} of {filled.size} cells were written by no rank stream")
        return out


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    run = Run(argv[1], argv[2], argv[3])
    print(f"{len(run.blocks)} rank stream(s), layout {run.layout}, precision {run.precision}, "
          f"committed steps {run.steps}, variables {run.variables()}")
    for name in (argv[4:] or [v for v in run.variables() if v not in ("x1", "x2", "x3", "lon", "lat")]):
        a = run.read(name)
        print(f"{name}: shape {a.shape} min {a.min():.6g} max {a.max():.6g} at step {run.steps - 1} "
              f"(t = {run.time(run.steps - 1):g})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
