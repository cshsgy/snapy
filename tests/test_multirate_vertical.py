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
3. the D1b-like tall column (tools/multirate/tall_ng4.yaml, 10 scale heights,
   95 m/s jet): one fb rho 3 n 6 step with the update keeps |p'/p| at the top
   level below 0.1 at every stage and takes the step without a retry (the
   reflecting lid of 99bbdfb1 piled the deep p' up at the top and retried);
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


TALL_DECK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "multirate", "tall_ng4.yaml")
TOP_TOL = 0.1    # |p'/p| at the top level, every stage of the step
TALL_RHO, TALL_WIND, TALL_T0, TALL_RD, TALL_P0, TALL_GRAV = 3.0, 95.0, 100.0, 3940.0, 1.0e6, 8.87


def tall_column(device):
    """the D1b-like column (tools/multirate/tall_ng4.yaml: the deck's 71 faces, its forcings, no
    sponge) as a 10-scale-height cold isothermal column under a 95 m/s solid-body jet: one fb rho 3
    n 6 step with the vertical update must keep the fast deviation's p'/p at the top level below
    TOP_TOL at every stage and take the step without a retry. Under the reflecting lid of
    99bbdfb1 the column solve carried the deep absolute p' to the top (0.12-0.16 of p here, O(1)
    on D1b) and the step retried."""
    import tempfile
    import yaml
    from snapy import Mesh, MeshOptions, kIPR
    from gate import isothermal_state, panel_of
    with open(TALL_DECK) as f:
        d = yaml.safe_load(f)
    d["integration"]["execution"] = "eager"
    d["integration"]["execution-strict"] = False
    d["integration"]["multirate"] = fb(True)
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(d, f)
    f.close()
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    blocks = list(mesh.blocks)
    os.environ.setdefault("SNAPY_BLOCKS_PER_PROCESS", str(len(blocks)))
    mv, p_top = [], []
    for i, blk in enumerate(blocks):
        blk.to(torch.device(device), torch.float64)
        w = dict(blk.named_buffers())["hydro.D"].detach().clone().zero_()
        isothermal_state(blk, w, panel_of(blk, i), smooth=False, rd=TALL_RD, t0=TALL_T0, p0=TALL_P0,
                         grav=TALL_GRAV, wind=TALL_WIND)
        p_top.append(C.interior(blk, w)[kIPR][..., -1].double().clone())
        mv.append({"hydro_w": w})
    mv, _ = mesh.initialize(mv)
    dt = TALL_RHO * float(mesh.max_time_step(mv))
    worst = 0.
    for s in range(4):
        mesh.forward(mv, dt, s)
        for blk, v, p in zip(blocks, mv, p_top):
            e = v["hydro_u"].double() - blk.state_storage("multirate.ybar").double()
            coord = blk.module("coord")
            gm1 = blk.state_storage("multirate.gm1").double()[coord.kl():coord.ku() + 1, coord.jl():coord.ju() + 1, -1]
            pp = C.interior(blk, e)[kIPR][..., -1] * gm1 / p
            worst = max(worst, float(pp.abs().max()))
            assert torch.isfinite(v["hydro_u"]).all(), f"stage {s}: nonfinite state"
    redo = int(mesh.check_redo(mv))
    print(f"tall column: max |p'/p| at the top over the stages {worst:.3e} (tol {TOP_TOL}); redo {redo}")
    assert worst <= TOP_TOL, f"top-level p'/p {worst:.3e} above {TOP_TOL}"
    assert redo == 0, "the tall-column step asked for a retry"


CORNER_SKIP = 1  # the interior cells each way of the corner squares in the knobs test


def knobs(device, states):
    """the corner null test's knobs (ADI thread 1797064501): with
    SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP=W the column update leaves the four (nghost + W)^2
    corner squares of every block untouched (m1 response exactly zero there, nonzero at the
    neighbouring columns), and SNAPY_MULTIRATE_VERTICAL_COURANT=0 (the whole-substep solve of
    99bbdfb1) takes a step that differs from the default relief"""
    from snapy import kIV1, kIPR
    ng = 4
    os.environ["SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP"] = str(CORNER_SKIP)
    try:
        mesh, blocks, mv = C.build(ng, fb(True), device, states)
    finally:
        del os.environ["SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP"]
    mesh.multirate_begin(mv)
    w = ng + CORNER_SKIP
    for blk, v in zip(blocks, mv):
        coord = blk.module("coord")
        il, iu = coord.il(), coord.iu()
        gm1 = blk.state_storage("multirate.gm1").double()
        p = v["hydro_w"][kIPR].double()
        e = torch.zeros_like(v["hydro_u"]).double()
        e[kIPR][..., il:iu + 1] = EPS * p[..., il:iu + 1] / gm1
        e = blk.multirate_vertical(e, 1.0)
        m1 = e[kIV1][..., il:iu + 1].abs().amax(-1)   # (nc3, nc2)
        nc3, nc2 = m1.shape
        corner = torch.zeros(nc3, nc2, dtype=torch.bool, device=m1.device)
        for ks in (slice(0, w), slice(nc3 - w, nc3)):
            for js in (slice(0, w), slice(nc2 - w, nc2)):
                corner[ks, js] = True
        assert float(m1[corner].max()) == 0., f"corner-skip {CORNER_SKIP}: a corner column moved, {float(m1[corner].max()):.2e}"
        ring = torch.zeros_like(corner)   # the columns just outside the squares, along both edges
        for k in (w, nc3 - 1 - w):
            ring[k, :w] = True
            ring[k, nc2 - w:] = True
        for j in (w, nc2 - 1 - w):
            ring[:w, j] = True
            ring[nc3 - w:, j] = True
        assert float(m1[ring].min()) > 0., "corner-skip: a column outside the squares did not move"
    out = {}
    for kappa in ("2", "0"):
        # kappa is read when the step freezes its coefficients (begin_step), so the
        # variable stays set over the step
        os.environ["SNAPY_MULTIRATE_VERTICAL_COURANT"] = kappa
        try:
            mesh, blocks, mv = C.build(ng, fb(True), device, states)
            dt = RHO * float(mesh.max_time_step(mv))
            for s in range(4):
                mesh.forward(mv, dt, s)
        finally:
            del os.environ["SNAPY_MULTIRATE_VERTICAL_COURANT"]
        out[kappa] = [C.interior(blk, v["hydro_u"]).detach().double().cpu() for blk, v in zip(blocks, mv)]
        for u in out[kappa]:
            assert torch.isfinite(u).all(), f"kappa {kappa}: nonfinite step"
    d = max(float((a[kIV1] - b[kIV1]).abs().max()) for a, b in zip(out["0"], out["2"]))
    print(f"knobs: corner-skip {CORNER_SKIP} squares still; max |m1 kappa 0 - kappa 2| {d:.3e}")
    assert d > 0., "SNAPY_MULTIRATE_VERTICAL_COURANT=0 left the step unchanged"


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
    knobs(device, states)
    tall_column(device)
    print("PASSED")


if __name__ == "__main__":
    main()
