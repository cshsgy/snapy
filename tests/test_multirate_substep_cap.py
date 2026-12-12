#!/usr/bin/env python3
"""The diagnostic substep cap of the multirate fast loop (ADI thread 1797049914, the
"p' after one substep" check): SNAPY_MULTIRATE_SUBSTEP_CAP=N makes every stage run only
the first N of its n_i substeps, tau and the forcing per substep unchanged (gate.py
--fast-substep-cap). Read by the multirate constructor, so it is set before the mesh is
built. The test: the sixpanel deck at nghost 4, fb rho 3 n 6 (n_i = 3, 6, 3, 6), one step:
a cap of 6 (no stage exceeds it) is bitwise the uncapped step on every panel and row; a cap
of 1 differs from it and stays finite.

  python test_multirate_substep_cap.py [cpu|cuda]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "multirate"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WATCHDOG_S = 900


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    from test_multirate_fb_corners import start_states, one_step
    fb = {"substeps": 6, "fast-operator": "fb"}
    states = start_states(dev)
    os.environ.pop("SNAPY_MULTIRATE_SUBSTEP_CAP", None)
    base = one_step(4, fb, dev, 3.0, states)
    os.environ["SNAPY_MULTIRATE_SUBSTEP_CAP"] = "6"
    cap6 = one_step(4, fb, dev, 3.0, states)
    os.environ["SNAPY_MULTIRATE_SUBSTEP_CAP"] = "1"
    cap1 = one_step(4, fb, dev, 3.0, states)
    os.environ.pop("SNAPY_MULTIRATE_SUBSTEP_CAP", None)
    ok = True
    for p in range(len(base)):
        same6 = bool(torch.equal(base[p], cap6[p]))
        ref = base[p].abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
        d1 = float(((cap1[p] - base[p]).abs().flatten(1).max(dim=1).values / ref).max())
        fin = bool(torch.isfinite(cap1[p]).all())
        this = same6 and d1 > 1e-12 and fin
        ok = ok and this
        print(f"substep cap: panel {p}: cap 6 bitwise the uncapped step {same6}; cap 1 differs by {d1:.2e} "
              f"of the row scale, finite {fin}: {'ok' if this else 'FAIL'}", flush=True)
    print("substep cap: " + ("PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
