#!/usr/bin/env python3
"""The vertical (m1, p') response inside the fb substep (ADI thread
1797051161: the fast loop built the stage-2 imbalance on D1b because its
substeps move p' horizontally with no vertical outlet; the vertically implicit
column update of integration/multirate/vertical adds one).

On the gate deck (sixpanel ng4, the noisy isothermal state of
test_multirate_fb_corners), after multirate_begin:

1. the vertical column solve alone (MeshBlock.multirate_vertical) on a
   deviation whose only nonzero row is a p'(x1) bump proportional to the base
   pressure: the m1 row must match the
   linear response -tau x (the x1 face difference of the face-mean p', area
   weighted over the cell volume, the form of gate.py's Gp') to REL_TOL (the
   backward-Euler correction is O(acoustic Courant^2) at the tau used), and
   the column sums of rho' and E' (volume weighted) are unchanged to CONS_TOL
   up to the work of gravity on the solved m1 (the walls carry no fast flux);
2. one full fb rho 3 n 6 step with the update on is finite and differs from
   the step with it off in the m1 row (the update is live in the stage loop;
   there it acts on the loop's own deviation, what the horizontal halves built
   in the stage plus its vertical responses, not on the restart deviation
   u0 - Ybar_i or the forcing increments, which the hydro balanced itself).

  python test_multirate_vertical.py [cpu|cuda]
"""
import faulthandler
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_multirate_fb_corners as C  # noqa: E402

WATCHDOG_S = 900
REL_TOL = 0.05
CONS_TOL = 1e-12
RHO = 3.0
N = 6
EPS = 1e-3  # p' / p of the bump
GRAV = -9.8  # the gate deck's grav1
VERT_COURANT = 0.02  # tau c / dz of the substep in test 1


def fb(vertical):
    return {"substeps": N, "fast-operator": "fb", "vertical": vertical}


def face_gradient(blk, pp, il, iu):
    """-(A1 pf)|_{i+1/2} - (A1 pf)|_{i-1/2} over V at the interior cells, pf the face
    mean of pp (ghost rows take the nearest interior cell), gate.py's Gp' form"""
    coord = blk.module("coord")
    p = pp.clone()
    p[..., :il] = p[..., il:il + 1]
    p[..., iu + 1:] = p[..., iu:iu + 1]
    pf = torch.zeros_like(p)
    pf[..., 1:] = 0.5 * (p[..., :-1] + p[..., 1:])
    A1 = coord.face_area1().to(p)
    V = coord.cell_volume().to(p)
    g = torch.zeros_like(p)
    g[..., il:iu + 1] = (A1[..., il + 1:iu + 2] * pf[..., il + 1:iu + 2]
                         - A1[..., il:iu + 1] * pf[..., il:iu + 1]) / V[..., il:iu + 1]
    return -g


def substep_response(device, states):
    from snapy import kIDN, kIV1, kIV2, kIV3, kIPR
    mesh, blocks, mv = C.build(4, fb(True), device, states)
    worst = 0.
    mesh.multirate_begin(mv)  # the mesh-level entry points: the substep's exchange needs every block
    # tau at a small VERTICAL acoustic Courant number (the deck's acoustic step is set by
    # the 700 km panel cells; the 1.25 km layers would put tau c / dz near 14, where the
    # backward-Euler response is the relaxed one, not -tau Gp')
    tau = None
    for blk in blocks:
        coord = blk.module("coord")
        il, iu = coord.il(), coord.iu()
        c = (blk.state_storage("multirate.rhoc") / blk.state_storage("multirate.rho")).double()
        dz = (coord.cell_volume() / coord.face_area1()[..., :-1])[..., il:iu + 1].double()
        t = VERT_COURANT * float(dz.min()) / float(c.max())
        tau = t if tau is None else min(tau, t)
    es, pps, befores = [], [], []
    for blk, v in zip(blocks, mv):
        coord = blk.module("coord")
        il, iu = coord.il(), coord.iu()
        gm1 = blk.state_storage("multirate.gm1").double()     # (nc3, nc2, ni)
        p = v["hydro_w"][kIPR].double()
        e = torch.zeros_like(v["hydro_u"]).double()
        ni = iu - il + 1
        x = torch.arange(ni, dtype=torch.float64, device=p.device)
        prof = torch.sin(torch.pi * (x + 0.5) / ni)          # zero gradient nowhere inside
        pp = torch.zeros_like(p)
        pp[..., il:iu + 1] = EPS * p[..., il:iu + 1] * prof
        e[kIPR][..., il:iu + 1] = pp[..., il:iu + 1] / gm1    # p' = gm1 E'
        V = coord.cell_volume().to(p)
        befores.append([(e[r][..., il:iu + 1] * V[..., il:iu + 1]).sum(-1) for r in (kIDN, kIPR)])
        es.append(e)
        pps.append(pp)
    es = [blk.multirate_vertical(e, tau) for blk, e in zip(blocks, es)]
    for blk, v, e, pp, before in zip(blocks, mv, es, pps, befores):
        coord = blk.module("coord")
        il, iu = coord.il(), coord.iu()
        V = coord.cell_volume().to(e)
        inter = e[..., coord.kl():coord.ku() + 1, coord.jl():coord.ju() + 1, il:iu + 1]
        assert torch.isfinite(inter).all(), "nonfinite after the substep"
        expect = tau * face_gradient(blk, pp, il, iu)
        got = e[kIV1]
        sel = (slice(coord.kl(), coord.ku() + 1), slice(coord.jl(), coord.ju() + 1), slice(il, iu + 1))
        scale = float(expect[sel].abs().max())
        assert scale > 0.
        err = float((got[sel] - expect[sel]).abs().max()) / scale
        worst = max(worst, err)
        after = [(e[r][..., il:iu + 1] * V[..., il:iu + 1]).sum(-1) for r in (kIDN, kIPR)]
        # the walls carry no fast flux: the column mass is unchanged and the column energy
        # changes by the work of gravity on the solved vertical momentum, tau g sum(V m1*)
        work = tau * GRAV * (e[kIV1][..., il:iu + 1] * V[..., il:iu + 1]).sum(-1)
        for r, b, a, src in zip(("rho", "E"), before, after, (0., work)):
            ref = float((e[kIPR][..., il:iu + 1].abs() * V[..., il:iu + 1]).sum(-1).max())
            d = float((a - b - src).abs().max()) / ref
            assert d <= CONS_TOL, f"column {r} not conserved by the vertical update: {d:.2e}"
    print(f"substep response: max rel error of m1 vs -tau Gp' {worst:.3e} (tol {REL_TOL})")
    assert worst <= REL_TOL, f"m1 response off by {worst:.3e}"


def full_step(device, states):
    from snapy import kIV1
    out = {}
    for vertical in (False, True):
        mesh, blocks, mv = C.build(4, fb(vertical), device, states)
        dt = RHO * float(mesh.max_time_step(mv))
        for s in range(4):
            mesh.forward(mv, dt, s)
        out[vertical] = [C.interior(blk, v["hydro_u"]).detach().double().cpu() for blk, v in zip(blocks, mv)]
        for u in out[vertical]:
            assert torch.isfinite(u).all(), f"vertical={vertical}: nonfinite step"
    d = max(float((a[kIV1] - b[kIV1]).abs().max()) for a, b in zip(out[True], out[False]))
    print(f"full step: max |m1 on - off| {d:.3e}")
    assert d > 0., "the vertical update left the stage loop unchanged"


def main():
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("cuda not available; skipped")
        return
    torch.manual_seed(0)
    states = C.start_states(device)
    substep_response(device, states)
    full_step(device, states)
    print("PASSED")


if __name__ == "__main__":
    main()
