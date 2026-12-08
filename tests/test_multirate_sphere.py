#!/usr/bin/env python3
"""The horizontal multirate step on the six-panel cubed sphere (CUDA).

Cases, on test_cubed_sphere_capture's six-panel deck (ideal-moist, hllc,
weno5, radial gravity, solid-body zonal wind, warm bubble) with
integration.type rk3s4 and the vertical implicit correction on
(implicit-scheme 1):

  zero      substeps 0 against main (the option absent) over NSTEPS steps,
            eager: every conservative row within TOL_ZERO of main on its own
            scale (rev 7's per-row norm; the operator-zero path leaves Y_i to
            the control's combine, so this is bitwise)
  capture   substeps N under strict cuda-graph execution against the same
            step eagerly, bitwise after every stage; execution_report() shows
            eager = 0, captures = graphs = 4 stages x 6 blocks x segments,
            replays growing by graphs per step (test 5)

  python test_multirate_sphere.py [zero|capture ...]
"""
import faulthandler
import sys

import torch

from cuda_build import build_has_cuda, skip
import test_cubed_sphere_capture as tcs
from test_cubed_sphere_capture import KEYS

NSTEPS = 20
NSUB = 4
TOL_ZERO = 1.0e-13
WATCHDOG_S = 840


def make(execution, strict, substeps, implicit=1):
    """tcs.make with the integration block of the deck rewritten"""
    base_deck = tcs.deck

    def patched(*args):
        d = base_deck(*args)
        d["integration"]["type"] = "rk3s4"
        d["integration"]["implicit-scheme"] = implicit
        if substeps is not None:
            d["integration"]["multirate"] = {"substeps": substeps}
        return d

    tcs.deck = patched
    try:
        return tcs.make(execution, strict, False, False)
    finally:
        tcs.deck = base_deck


def row_errors(a, b, blocks):
    nrow = a[0]["hydro_u"].shape[0]
    num = [0.] * nrow
    den = [0.] * nrow
    for va, vb, blk in zip(a, b, blocks):
        c = blk.module("coord")
        il, iu = c.il(), c.iu()
        jl, ju = c.jl(), c.ju()
        kl, ku = c.kl(), c.ku()
        ua = va["hydro_u"][:, kl:ku + 1, jl:ju + 1, il:iu + 1]
        ub = vb["hydro_u"][:, kl:ku + 1, jl:ju + 1, il:iu + 1]
        for r in range(nrow):
            num[r] = max(num[r], float((ua[r] - ub[r]).abs().max()))
            den[r] = max(den[r], float(ub[r].abs().max()))
    return [n / d if d > 0 else 0. for n, d in zip(num, den)]


def steps(mesh, mv, dt, nsteps, stages=4):
    for _ in range(nsteps):
        for s in range(stages):
            mesh.forward(mv, dt, s)


def check_zero():
    main, mb, mv = make("eager", False, None)
    zero, zb, zv = make("eager", False, 0)
    dt = 0.5 * float(main.max_time_step(mv))
    steps(main, mv, dt, NSTEPS)
    steps(zero, zv, dt, NSTEPS)
    err = row_errors(zv, mv, zb)
    ok = max(err) <= TOL_ZERO
    print(f"zero: substeps 0 vs main over {NSTEPS} steps, max rel per row {max(err):.3e} "
          f"{'ok' if ok else 'FAIL'} rows {['%.1e' % e for e in err]}", flush=True)
    assert ok, err
    assert all(bool(torch.isfinite(v["hydro_u"]).all()) for v in zv)


def check_capture():
    graph, gb, gv = make("cuda-graph", True, NSUB)
    for i, b in enumerate(gb):
        why = b.execution_capability(gv[i])["eager_reasons"]
        assert not why, ("capture", "block", i, "refused:", why)
    eager, eb, ev = make("eager", False, NSUB)
    dt = 0.5 * float(eager.max_time_step(ev))
    nb = len(gb)
    for n in range(NSTEPS):
        for s in range(4):
            graph.forward(gv, dt, s)
            eager.forward(ev, dt, s)
            for i in range(nb):
                for k in KEYS:
                    if k in gv[i]:
                        assert torch.equal(gv[i][k], ev[i][k]), ("capture", "step", n, "stage", s,
                                                                   "block", i, k)
        r = graph.execution_report()
        assert r["eager"] == 0, (n, r)
        assert r.get("host", 0) == 0, (n, "a scheduled host segment on the Mesh path", r)
        assert r.get("recaptures", 0) == 0, (n, "a re-capture", r)
        if n == 0:
            graphs = r["graphs"]
            assert r["captures"] == graphs > 0 and r["replays"] == graphs, (n, r)
            captures0, replays0, cuts0 = r["captures"], r["replays"], r.get("cuts", 0)
        else:
            assert r["captures"] == captures0 and r["graphs"] == graphs, (n, r)
            assert r.get("cuts", 0) == cuts0, (n, "the cut count moved", r)
            assert r["replays"] - replays0 == graphs, (n, r)
            replays0 = r["replays"]
    print(f"capture: strict cuda-graph equals eager bitwise over {NSTEPS} steps at substeps {NSUB}, "
          f"{ {k: r[k] for k in ('captures', 'graphs', 'replays', 'eager', 'cuts', 'host')} }",
          flush=True)


def main():
    if not build_has_cuda():
        skip("CUDA unavailable")
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    only = set(sys.argv[1:])
    if not only or "zero" in only:
        check_zero()
    if not only or "capture" in only:
        check_capture()
    faulthandler.cancel_dump_traceback_later()
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
