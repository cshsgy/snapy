#!/usr/bin/env python3
"""The fb fast operator's exchange cadence on the cubed sphere (ADI speed item 3, D1b
clamp round): with 4 ghost rows the fb cadence exchanges once per two substeps and
advances the ghost cells in the first substep of a round; on the gnomonic panels the
sweep across a ghost column reads the halo's corner blocks, which the panel exchange
does not make valid, and the second substep carries them into the first interior
ring. Variant B never reads a corner block. Measured (8dbf566a, sixpanel at rest +
the per-panel 1e-3 density noise): fb at nghost 4 vs fb at nghost 3 differs by
2.5e-3 of max |m2| in the first interior ring against 3e-5 for the control, on
every panel.

The test: the sixpanel deck at nghost 3 and at nghost 4 (the same state, regridded),
one multirate step of fb rho 3 n 6 and one control step from each; the fb pair's
difference in the first interior ring, on the row's scale, must stay within RING_TOL
times the control pair's difference there (the nghost dependence of the solver
itself, pad-width round-off), for every panel and the rho, m2, m3 and E rows.

  python test_multirate_fb_corners.py [cpu|cuda]
"""
import os
import sys
import tempfile

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "multirate"))

WATCHDOG_S = 900
RING_TOL = 10.
DECK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "multirate", "sixpanel_ng4.yaml")


def deck(nghost, multirate):
    with open(DECK) as f:
        d = yaml.safe_load(f)
    d["geometry"]["cells"]["nghost"] = nghost
    d["integration"].pop("multirate", None)
    d["integration"]["execution"] = "eager"       # the gate deck pins strict CUDA graphs
    d["integration"]["execution-strict"] = False
    if multirate:
        d["integration"]["multirate"] = multirate
    return d


def build(nghost, multirate, device, states=None):
    """the mesh at nghost with the noisy isothermal state; states (from the nghost-3
    build) are regridded into the ghost width and copied in, ghosts included, so
    the two widths start from the same cells"""
    from snapy import Mesh, MeshOptions
    from gate import isothermal_state, panel_of, eos_of
    from regrid_checkpoint import regrid
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    d = deck(nghost, multirate)
    yaml.safe_dump(d, f)
    f.close()
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    cells = d["geometry"]["cells"]
    nx = (int(cells["nx1"]), int(cells["nx2"]), int(cells["nx3"]))
    blocks = list(mesh.blocks)
    os.environ.setdefault("SNAPY_BLOCKS_PER_PROCESS", str(len(blocks)))
    mv = []
    for i, blk in enumerate(blocks):
        blk.to(torch.device(device), torch.float64)
        w = dict(blk.named_buffers())["hydro.D"].detach().clone().zero_()
        isothermal_state(blk, w, panel_of(blk, i), smooth=False)
        mv.append({"hydro_w": w})
    mv, _ = mesh.initialize(mv)
    if states is not None:
        for i, blk in enumerate(blocks):
            u = regrid(states[i], nx, 3, nghost).to(mv[i]["hydro_u"].device)
            mv[i]["hydro_u"].copy_(u)
            eos_of(blk).compute("U->W", [mv[i]["hydro_u"], mv[i]["hydro_w"]])
    mesh.set_cycle(1)
    return mesh, blocks, mv


def start_states(device):
    """the nghost-3 start state of every block, ghosts included (its ghosts are the
    exchanged ones of mesh.initialize)"""
    mesh, blocks, mv = build(3, None, device)
    return [v["hydro_u"].detach().double().cpu().clone() for v in mv]


def interior(blk, t):
    c = blk.module("coord")
    return t[..., c.kl():c.ku() + 1, c.jl():c.ju() + 1, c.il():c.iu() + 1]


def one_step(nghost, multirate, device, rho, states):
    """one step from the common start state; the big step is rho x the deck's
    acoustic step; returns the interior states per block"""
    mesh, blocks, mv = build(nghost, multirate, device, states)
    dt = rho * float(mesh.max_time_step(mv))
    for s in range(4):
        mesh.forward(mv, dt, s)
    return [interior(blk, v["hydro_u"]).detach().double().cpu() for blk, v in zip(blocks, mv)]


def ring_diff(a, b):
    """per row: max |a - b| over the first interior ring and over the cells two or
    more in, on the scale of max |a| of the row"""
    d = (a - b).abs()
    n3, n2 = d.shape[1], d.shape[2]
    j = torch.arange(n3)[:, None].expand(n3, n2)
    k = torch.arange(n2)[None, :].expand(n3, n2)
    e = torch.minimum(torch.minimum(j, n3 - 1 - j), torch.minimum(k, n2 - 1 - k))
    ring, deep = e == 0, e >= 2
    ref = a.abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
    return [float(d[r][ring].max() / ref[r]) for r in range(a.shape[0])], \
           [float(d[r][deep].max() / ref[r]) for r in range(a.shape[0])]


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    import faulthandler
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    from snapy import kIDN, kIV2, kIV3, kIPR
    rows = {"rho": kIDN, "m2": kIV2, "m3": kIV3, "E": kIPR}
    fb = {"substeps": 6, "fast-operator": "fb"}
    states = start_states(dev)
    ctl3, ctl4 = one_step(3, None, dev, 1.0, states), one_step(4, None, dev, 1.0, states)
    fb3, fb4 = one_step(3, fb, dev, 3.0, states), one_step(4, fb, dev, 3.0, states)
    ok = True
    for p in range(len(ctl3)):
        cr, cd = ring_diff(ctl3[p], ctl4[p])
        fr, fd = ring_diff(fb3[p], fb4[p])
        for name, r in rows.items():
            bound = RING_TOL * max(cr[r], 1e-14)
            this = fr[r] <= bound
            print(f"fb corners: panel {p} {name}: fb nghost 4 vs 3 ring {fr[r]:.2e} (two cells in {fd[r]:.2e}); "
                  f"control ring {cr[r]:.2e} (two cells in {cd[r]:.2e}); bound {bound:.2e}: {'ok' if this else 'FAIL'}",
                  flush=True)
            ok = ok and this
    print("PASSED" if ok else "FAILED (the fb cadence's nghost-4 halo reads the sphere's corner blocks)")
    faulthandler.cancel_dump_traceback_later()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
