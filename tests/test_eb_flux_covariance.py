#!/usr/bin/env python3
"""dynamics/flux-covariance with Cartesian embedded gravity (#405).

The #289 x1 covariance of the x2/x3 face fluxes and the corrected-PE gravity
work are a matched O(dx1^2) pair: the regular path books both, and embedded
gravity books both when flux-covariance is on (neither when it is off; that
default path is covered by test_eb_gravity). One test per promise:

  install       flux-covariance: true installs with explicit embedded gravity;
                x1-mass-covariance and the vertical implicit solver with the
                key are refused, each by a message that names it.
  pairing       with geometry but no cut cell, the x2 face fluxes and the
                covariance term equal those of the block without geometry.
  conservation  over terrain the isothermal rest state stays at rest, and a
                moving state conserves mass and E + PE + P (P the corrected PE
                of the booked cells) with covered cells untouched, also where
                redistribution could reach a booked slope input: a cut cell
                diagonal to it (ramp) or one row beyond the one-sided slope at
                the reflecting top wall (wall).
  seams         the corrected-PE edge work at a booking-mask edge on an x2
                seam (three ghost layers and seven), and across an x1
                seam (three and two), is booked once: two blocks equal one
                and both close E + PE + P (docs/derivations/405-embedded-
                corrected-pe-edge-work.md); an x2 split with one ghost layer
                is refused (#422), and so is an x1 split with one (#421).
"""

import math
import os
import tempfile
import unittest

import snapy
import torch
import yaml

TREF, PREF, GRAV = 250.0, 1.0e5, -9.81
NG = 3
DEVICE = torch.device("cpu")

# pairing and seams: round-off, relative to the row scale
ROUND = 1.0e-12
# conservation: test_eb_gravity's tolerances
REST_SPEED, BUDGET = 1.0e-9, 2.0e-12


def deck(*, cov=True, x1cov=False, x2=(-2400.0, 2400.0), periodic2=False,
         layout=None, scale=False, scheme=0, ng=NG):
    cfg = {
        "reference-state": {"Tref": TREF, "Pref": PREF},
        "species": [{"name": "dry", "composition": {"N": 2}, "cv_R": 2.5}],
        "geometry": {
            "type": "cartesian",
            "bounds": {"x1min": 0.0, "x1max": 2400.0, "x2min": x2[0],
                       "x2max": x2[1], "x3min": 0.0, "x3max": 1.0},
            "cells": {"nx1": 24, "nx2": 32, "nx3": 1, "nghost": ng},
        },
        "forcing": {"const-gravity": {"grav1": GRAV}},
        "dynamics": {
            "conversion-order": 2,
            "flux-covariance": cov,
            "x1-mass-covariance": x1cov,
            "riemann-solver": {"type": "hllc"},
            "reconstruct": {d: {"type": "weno5", "shock": False, "scale": scale}
                            for d in ("vertical", "horizontal")},
            "equation-of-state": {"type": "ideal-gas", "limiter": False,
                                  "gammad": 1.4, "weight": 0.02897025},
        },
        "boundary-condition": {"external": {
            f"x{i}-{s}": "reflecting" for i in range(1, 4)
            for s in ("inner", "outer")}},
        "integration": {"type": "rk3", "implicit-scheme": scheme, "cfl": 0.45,
                        "nlim": -1, "tlim": 1.0e9},
    }
    if periodic2:
        cfg["boundary-condition"]["external"]["x2-inner"] = "periodic"
        cfg["boundary-condition"]["external"]["x2-outer"] = "periodic"
    if layout:
        nb1, nb2 = layout
        # an x1 split needs the cubed layout (slab keeps x1 whole)
        cfg["distribute"] = {"layout": "cubed" if nb1 > 1 else "slab", "nb1": nb1, "nb2": nb2,
                             "nb3": 1, "blocks_per_process": nb1 * nb2}
    if ng < 3:  # the piecewise-constant reconstruction needs one ghost layer
        cfg["dynamics"]["reconstruct"] = {d: {"type": "dc"} for d in ("vertical", "horizontal")}
    return cfg


def write(cfg):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                    dir=os.getcwd())
    yaml.safe_dump(cfg, f)
    f.close()
    return f.name


def make_block(cfg):
    path = write(cfg)
    try:
        block = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(path))
    finally:
        os.unlink(path)
    block.to(DEVICE)
    return block


def make_mesh(cfg):
    path = write(cfg)
    try:
        mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(path))
    finally:
        os.unlink(path)
    for b in mesh.blocks:
        b.to(DEVICE, torch.float64)
    return mesh


def faces(block):
    coord = block.module("coord")
    return [coord.buffer(f"x{i}f").cpu() for i in (1, 2, 3)]


def height_geometry(block, height_of_x):
    """a 2-D x1-x2 height field over the block's own faces (ghosts included)"""
    z, x, y = faces(block)
    _, xx = torch.meshgrid(y, x, indexing="ij")
    return snapy.EmbeddedBoundaryGeometry.from_height_field(
        height_of_x(xx).to(z.dtype), z, x, y)


def open_geometry(block):
    """a height field below the lowest ghost face: geometry installed, every
    cell (ghosts included) regular. A floor ON x1min is not this: its first
    row has a closed lower face and is a cut cell."""
    z, _, _ = faces(block)
    floor = float(z[0] - (z[1] - z[0]))
    return height_geometry(block, lambda xx: torch.full_like(xx, floor))


def gas_constant(block):
    return 8.31446261815324 / block.module("hydro.eos").species_weight()


def blank(block):
    return torch.zeros_like(block.buffer("hydro.D")).cpu()


def initialize(block, w):
    return block.initialize({"hydro_w": w.to(DEVICE)})


def stages(block):
    return len(block.module("intg").stages)


def interior(block):
    return block.part((0, 0, 0), False)


def lapse_state(block, zc, xc):
    """a sheared, non-isothermal, horizontally varying dry state"""
    rd = gas_constant(block)
    kx = 2.0 * math.pi * (xc + 2400.0) / 4800.0
    temp = TREF + (-0.004 * zc + 1.5 * torch.sin(kx))
    # pressure of the isothermal column, the temperature perturbation carried
    # by the density: a column near hydrostatic balance that is not at rest
    p = PREF * torch.exp(GRAV * zc / (rd * TREF))
    w = blank(block)
    w[snapy.kIPR] = p
    w[snapy.kIDN] = p / (rd * temp)
    w[snapy.kIV2] = 6.0 + 4.0 * torch.sin(math.pi * zc / 2400.0) + 2.0 * torch.cos(kx)
    w[snapy.kIV1] = 0.5 * torch.sin(kx) * torch.sin(math.pi * zc / 2400.0)
    return w


def rel(a, b):
    """max over rows of max|a - b| / max|b| (velocity rows: the momentum)"""
    num = (a - b).abs().flatten(1).amax(1)
    den = b.abs().flatten(1).amax(1).clamp_min(1e-300)
    return float((num / den).max())


# --------------------------------------------------------------------------
def check_install():
    block = make_block(deck())
    eb = height_geometry(block, lambda xx: 215.0 + 137.0 * torch.cos(math.pi * xx / 2400.0))
    block.set_embedded_boundary(eb)  # main: "... no flux covariance ..."
    for cfg, keys in ((deck(x1cov=True), ("x1-mass-covariance",)),
                      (deck(scheme=1, x2=(-24000.0, 24000.0)), ("flux-covariance", "implicit"))):
        block = make_block(cfg)
        try:
            block.set_embedded_boundary(eb)
        except RuntimeError as e:
            assert all(k in str(e) for k in keys), str(e)
            print("install: rejected as expected:", str(e).splitlines()[0][:160])
            continue
        raise AssertionError(f"accepted with embedded gravity: {keys}")
    print("install: flux-covariance accepted with explicit embedded gravity")


def one_stage_f2(cov, geometry):
    # scale: true makes WENO5 invariant to the normalization's row factor,
    # so the two paths' x2 face states agree to round-off
    block = make_block(deck(cov=cov, periodic2=True, scale=True))
    if geometry:
        eb = open_geometry(block)
        assert int(eb.flags.max()) == 0
        block.set_embedded_boundary(eb)
    coord = block.module("coord")
    z1 = coord.buffer("x1v").cpu()
    x2 = coord.buffer("x2v").cpu()
    _, xx, zz = torch.meshgrid(torch.zeros(1, dtype=z1.dtype), x2, z1, indexing="ij")
    w = lapse_state(block, zz, xx)
    fields, _ = initialize(block, w)
    block.forward(fields, 0.1, 0)
    f2 = block.buffer("hydro.F2").cpu()
    return f2[:, :, NG:-NG, NG:-NG].clone()


def check_pairing():
    regular = {c: one_stage_f2(c, False) for c in (True, False)}
    embedded = {c: one_stage_f2(c, True) for c in (True, False)}
    d_flux = rel(embedded[True], regular[True])
    term_r = regular[True] - regular[False]
    term_e = embedded[True] - embedded[False]
    scale = regular[True][snapy.kIPR].abs().max()
    d_term = float((term_e - term_r).abs().max() / scale)
    size = float(term_r.abs().max() / scale)
    print(f"pairing: x2 flux, embedded vs no geometry, term on: {d_flux:.3e}; "
          f"term (on - off) difference {d_term:.3e}, term size {size:.3e} "
          "(of the max energy flux)")
    assert d_flux < ROUND, d_flux
    assert d_term < ROUND, d_term
    assert size > 1.0e3 * ROUND, size


def cpe_cells(eb, block=None, margin=1,
              bounds=((0.0, 2400.0), (-2400.0, 2400.0))):
    """cells whose corrected-PE work is booked: no input of the cell's own x1
    slope (centred, one-sided at a physical x1 end, centred across an x1
    seam) lies within margin of a cut or covered cell, diagonals included
    (the reach of state redistribution). With block, the ghost layers at the
    domain's reflecting walls (bounds) are mirrored, as set_embedded_boundary
    installs them, and a block face inside the domain is an x1 seam"""
    bad = eb.flags.ne(0)
    seam_lo = seam_hi = False
    ng = NG if block is None else block.options.coord().nghost()
    if block is not None:
        co = block.options.coord()
        seam_lo, seam_hi = co.x1min() != bounds[0][0], co.x1max() != bounds[0][1]
        for ax, lo, hi, (glo, ghi) in ((2, co.x1min(), co.x1max(), bounds[0]),
                                       (1, co.x2min(), co.x2max(), bounds[1])):
            n = bad.size(ax)
            if lo == glo:
                bad.narrow(ax, 0, ng).copy_(bad.narrow(ax, ng, ng).flip(ax))
            if hi == ghi:
                bad.narrow(ax, n - ng, ng).copy_(
                    bad.narrow(ax, n - 2 * ng, ng).flip(ax))
    writable = bad
    for axis in (2, 1, 0):
        if writable.size(axis) == 1:
            continue
        grown = writable.clone()
        for k in range(-margin, margin + 1):
            grown |= writable.roll(k, axis)
        writable = grown
    n1 = bad.size(2)
    is_, ie = ng, n1 - ng
    lo, hi = is_ - int(seam_lo), ie + int(seam_hi)
    j = torch.arange(hi - lo).clamp(1, hi - lo - 2) - 1   # centroid_slope_stencil
    rows = (lo + j)[is_ - lo:ie - lo]
    touched = torch.zeros_like(bad[..., is_:ie])
    for k in range(3):
        touched |= writable.index_select(-1, rows + k)
    out = torch.zeros_like(bad)
    out[..., is_:ie] = ~touched
    return out

def agnesi_height(xx):
    return 215.0 + 400.0 / (1.0 + (xx / 600.0) ** 2)


def ramp_height(xx):
    """a 45-degree-in-cells ramp: small cut cells sit diagonal to booked cells,
    so redistribution reaches cells next to a booked x1 slope"""
    return (600.0 + xx).clamp(-1000.0, 2000.0)


def wall_height(xx):
    """a flat floor at 2075 m under the reflecting top at 2400 m: the cut row
    (fraction 1/4) can redistribute into the rows the top row's one-sided
    slope reads"""
    return torch.full_like(xx, 2075.0)


def agnesi_run(moving, steps=30, height=agnesi_height):
    block = make_block(deck())
    eb = height_geometry(block, height)
    block.set_embedded_boundary(eb)
    sl = interior(block)[1:]
    alpha = eb.volume_fraction[sl]
    assert (alpha == 0).any() and ((alpha > 0) & (alpha < 1)).any()
    zc, xc = eb.cell_centroid[0], eb.cell_centroid[1]
    rd = gas_constant(block)
    if moving:
        w = lapse_state(block, zc, xc)
    else:
        w = blank(block)
        w[snapy.kIPR] = PREF * torch.exp(GRAV * zc / (rd * TREF))
        w[snapy.kIDN] = w[snapy.kIPR] / (rd * TREF)
    w[:, eb.volume_fraction == 0] = 0.0
    # interior covered cells (ghosts are refilled by the boundary functions)
    covered = torch.zeros_like(eb.volume_fraction, dtype=torch.bool)
    covered[sl] = alpha == 0
    fields, _ = initialize(block, w)
    potential = torch.where(alpha > 0, -GRAV * zc[sl], 0.0)
    booked = cpe_cells(eb, block)[sl]
    z1 = block.module("coord").buffer("x1v").cpu()
    dz = float(z1[NG + 1] - z1[NG])

    def totals():
        u = fields["hydro_u"].cpu()
        mass = u[snapy.kIDN][sl] * alpha
        pe = (mass * potential).sum()
        # corrected PE of the booked cells: -g dz^2/12 d(rho)/dx1, the slope
        # of the quadratic through x1 neighbours (one-sided at the walls)
        slope = torch.gradient(u[snapy.kIDN][sl], spacing=dz, dim=-1, edge_order=2)[0]
        p_corr = torch.where(booked, -GRAV * dz * dz / 12.0 * slope, 0.0).sum()
        e = (u[snapy.kIPR][sl] * alpha).sum() + pe
        return torch.stack([mass.sum(), e + p_corr, e])

    u0 = fields["hydro_u"].cpu().clone()
    initial = totals()
    for _ in range(steps):
        dt = block.max_time_step(fields)
        for stage in range(stages(block)):
            block.forward(fields, dt, stage)
        assert block.check_redo(fields) == 0
        block.inc_cycle()
    u = fields["hydro_u"].cpu()
    err = ((totals() - initial) / initial).abs()
    # the third total is E + PE alone, for the report
    fluid = alpha > 0
    speed = float((u[1:4][(slice(None), *sl)] / u[snapy.kIDN][sl])[:, fluid].abs().max())
    untouched = torch.equal(u[:, covered], u0[:, covered])
    return err, speed, untouched


def check_conservation():
    err, speed, untouched = agnesi_run(False)
    print(f"conservation, agnesi rest: max speed {speed:.3e}, mass/E+PE+P drift "
          f"{err[0]:.2e}/{err[1]:.2e}, covered untouched {untouched}")
    assert speed < REST_SPEED, speed
    assert float(err[:2].max()) < BUDGET, err
    assert untouched
    # agnesi: smooth ridge; ramp: small cut cells diagonal to booked cells;
    # wall: a cut row one row beyond the top row's one-sided slope
    for name, height in (("agnesi", agnesi_height), ("ramp", ramp_height),
                         ("wall", wall_height)):
        err, _, untouched = agnesi_run(True, height=height)
        print(f"conservation, {name} moving: mass/E+PE+P drift "
              f"{err[0]:.2e}/{err[1]:.2e} (E+PE alone {err[2]:.2e}), "
              f"covered untouched {untouched}")
        assert float(err[:2].max()) < BUDGET, (name, err)
        assert untouched, name


def step_height(xx, top=300.0):
    """terrain top m high left of x = -300 m, below the grid from x = -150 m:
    the steep cut column is global column 14 of 32, so the booking mask is
    off in column 15 (one-cell margin) and on in column 16, the first column
    of the second block when the mesh splits x2 in two. With top = 1300 m
    the mask switch spans rows 0-15 and crosses the x1 midplane (row 12)"""
    return torch.where(xx <= -299.0, torch.full_like(xx, top), torch.full_like(xx, -1000.0))


def seam_run(layout, moving, steps=5, dt=0.1, top=300.0, ng=NG, cov=True):
    mesh = make_mesh(deck(layout=layout, ng=ng, cov=cov))
    blocks = list(mesh.blocks)
    init, geos = [], []
    rd = None
    for b in blocks:
        eb = height_geometry(b, lambda xx: step_height(xx, top))
        b.set_embedded_boundary(eb)
        geos.append(eb)
        rd = gas_constant(b)
        if moving:
            w = lapse_state(b, eb.cell_centroid[0], eb.cell_centroid[1])
        else:
            w = blank(b)
            w[snapy.kIPR] = PREF * torch.exp(GRAV * eb.cell_centroid[0] / (rd * TREF))
            w[snapy.kIDN] = w[snapy.kIPR] / (rd * TREF)
        w[:, eb.volume_fraction == 0] = 0.0
        init.append({"hydro_w": w.to(DEVICE)})
    mv, _ = mesh.initialize(init)

    def totals():
        # the corrected PE reads the x1 slope of the whole column, so the
        # blocks of an x1 split are joined first (x2 splits join trivially)
        parts = {}
        for b, v, eb in zip(blocks, mv, geos):
            sl = interior(b)[1:]
            u = v["hydro_u"].cpu()
            x1 = float(b.buffer("coord.x1v").cpu()[ng])
            x2 = float(b.buffer("coord.x2v").cpu()[ng])
            parts.setdefault(x2, []).append((x1, u[snapy.kIDN][sl], u[snapy.kIPR][sl],
                                             eb.volume_fraction[sl], eb.cell_centroid[0][sl],
                                             cpe_cells(eb, b)[sl]))
        out = torch.zeros(2, dtype=torch.float64)
        for col in parts.values():
            col.sort(key=lambda c: c[0])
            rho, e, alpha, zc, keep = [torch.cat([c[i] for c in col], -1) for i in range(1, 6)]
            mass = rho * alpha
            pe = (mass * torch.where(alpha > 0, -GRAV * zc, 0.0)).sum()
            dz = 2400.0 / 24
            slope = torch.gradient(rho, spacing=dz, dim=-1, edge_order=2)[0]
            p_corr = torch.where(keep, -GRAV * dz * dz / 12.0 * slope, 0.0).sum()
            out += torch.stack([mass.sum(), (e * alpha).sum() + pe + p_corr])
        return out

    initial = totals()
    for step in range(steps):
        mesh.set_cycle(step + 1)
        for stage in range(stages(blocks[0])):
            mesh.forward(mv, dt, stage)
        assert mesh.check_redo(mv) == 0
    err = ((totals() - initial) / initial).abs()
    states = []
    for b, v in zip(blocks, mv):
        x1v = b.buffer("coord.x1v").cpu()[ng:-ng]
        x2v = b.buffer("coord.x2v").cpu()[ng:-ng]
        states.append((x1v, x2v, v["hydro_u"].cpu()[:, :, ng:-ng, ng:-ng].clone()))
    return states, err, geos


def check_seams():
    # the mask edge sits on the seam: off in global column 15, on in column 16
    _, _, geos = seam_run((1, 1), False, steps=0)
    m = cpe_cells(geos[0])[0, NG:-NG, NG:-NG]
    assert bool((~m[15] & m[16]).any()), "no mask switch on the seam face"
    single, err1, _ = seam_run((1, 1), True)
    split, err2, _ = seam_run((1, 2), True)
    d = rel(assemble(split), assemble(single))
    print(f"seams x2: mask switches on the seam in {int((~m[15] & m[16]).sum())} rows; "
          f"two blocks vs one {d:.3e}; mass/E+PE+P drift one block "
          f"{err1[0]:.2e}/{err1[1]:.2e}, two blocks {err2[0]:.2e}/{err2[1]:.2e}")
    assert d < ROUND, d
    assert float(err1.max()) < BUDGET and float(err2.max()) < BUDGET, (err1, err2)
    # the same edge across an x1 seam: a 1300 m step puts the switch in rows
    # 0-15, across the x1 midplane of a 24-row column split in two
    single, err1, _ = seam_run((1, 1), True, top=1300.0)
    split, err2, _ = seam_run((2, 1), True, top=1300.0)
    d = rel(assemble(split), assemble(single))
    print(f"seams x1: two blocks along x1 vs one {d:.3e}; mass/E+PE+P drift one block "
          f"{err1[0]:.2e}/{err1[1]:.2e}, two blocks {err2[0]:.2e}/{err2[1]:.2e}")
    assert d < ROUND, d
    assert float(err1.max()) < BUDGET and float(err2.max()) < BUDGET, (err1, err2)
    # the x1 seam with two ghost layers, key on and off (#421): two blocks
    # equal one, which closes E + PE + P (key off: mass); with one ghost
    # layer the split is refused at setup (cut cells on the seam make the two
    # blocks differ from one)
    for cov in (True, False):
        single, err1, _ = seam_run((1, 1), True, top=1300.0, ng=2, cov=cov)
        split, err2, _ = seam_run((2, 1), True, top=1300.0, ng=2, cov=cov)
        d = rel(assemble(split), assemble(single))
        print(f"seams x1, nghost 2, key {'on' if cov else 'off'}: two blocks vs one "
              f"{d:.3e}; mass/E+PE+P drift one block {err1[0]:.2e}/{err1[1]:.2e}")
        assert d < ROUND and float(err2[0]) < BUDGET, (cov, d, err2)
        assert float((err1 if cov else err1[:1]).max()) < BUDGET, (cov, err1)
        try:
            seam_run((2, 1), True, top=1300.0, ng=1, cov=cov)
        except RuntimeError as e:
            assert "#421" in str(e), str(e)
            print("seams x1, one ghost layer: refused:", str(e).splitlines()[0][:120])
            continue
        raise AssertionError(f"x1 split with one ghost layer accepted (key {cov})")
    # an x2 split with one ghost layer is refused at setup, key on and off
    # (#422: cut cells on the seam lose mass there)
    for cov in (True, False):
        try:
            seam_run((1, 2), True, ng=1, cov=cov)
        except RuntimeError as e:
            assert "#422" in str(e), str(e)
            print("seams x2, one ghost layer: refused:", str(e).splitlines()[0][:120])
            continue
        raise AssertionError(f"x2 split with one ghost layer accepted (key {cov})")
    # and with more ghost layers than redistribution's halo (seven), with the
    # key on and off (off, P is not booked: only mass is conserved)
    for cov in (True, False):
        single, err1, _ = seam_run((1, 1), True, ng=7, cov=cov)
        split, err2, _ = seam_run((1, 2), True, ng=7, cov=cov)
        d = rel(assemble(split), assemble(single))
        print(f"seams x2, seven ghost layers, key {'on' if cov else 'off'}: two blocks vs one "
              f"{d:.3e}; mass/E+PE+P drift two blocks {err2[0]:.2e}/{err2[1]:.2e}")
        assert d < ROUND, d
        drift = err2 if cov else err2[:1]
        assert float(drift.max()) < BUDGET, (cov, err2)


def assemble(states):
    x1 = sorted({float(v) for s in states for v in s[0]})
    x2 = sorted({float(v) for s in states for v in s[1]})
    nvar = states[0][2].size(0)
    out = torch.full((nvar, 1, len(x2), len(x1)), float("nan"), dtype=torch.float64)
    for x1v, x2v, u in states:
        i0 = x1.index(float(x1v[0]))
        j0 = x2.index(float(x2v[0]))
        out[:, :, j0:j0 + x2v.numel(), i0:i0 + x1v.numel()] = u
    return out


class EmbeddedFluxCovariance(unittest.TestCase):
    def test_install(self):
        check_install()

    def test_pairing(self):
        check_pairing()

    def test_conservation(self):
        check_conservation()

    def test_seams(self):
        check_seams()


if __name__ == "__main__":
    unittest.main(verbosity=2)
