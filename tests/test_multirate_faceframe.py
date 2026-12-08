#!/usr/bin/env python3
"""The face frame of the multirate fast flux on the gnomonic panel (design
delta r3, section 7, test 9): for a perturbation that is a pure right-moving
acoustic wave in the local face frame of one horizontal direction, the fast
flux of that direction equals an independent python composition of the
transforms of section 1 to round-off:

  cell quantities       dp = (gamma - 1) dE and q = rho_bar c_bar v^a with
                        v^a = raise(dm / rho_bar)^(a), the contravariant
                        normal component of the covariant momentum
  face values           upwind5 linear weights of dp and q, each
                        characteristic in its own direction, then
                        w+-_f = dp+-_f +- sin(theta_f) q+-_f (the face sine
                        at the face, as the control's prim2local2_/3_)
  Godunov               dp* = (w+_f + w-_f) / 2, du* = (w+_f - w-_f) / (2 rho c)_f
  flux rows             F_m(normal) = dp* sin(theta_f), F_m(tangential) = 0
                        (the inverse face rotation of (dp*, 0)), F_rho =
                        rho_f du*, F_E = h_f F_rho with h = c^2 / (gamma - 1)

with the gnomonic angle from the analytic equiangular formulas (x = tan
alpha, y = tan beta, C = sqrt(1 + x^2), D = sqrt(1 + y^2), cos theta =
-x y / (C D), sin theta = sqrt(1 + x^2 + y^2) / (C D)) at the cells and at
the faces, checked against the coordinate's own buffers. The wave sets
dm_normal = sin(theta_c) dp / c so that w- = 0 and w+ = 2 dp. The flux is
taken from one substep of length zero (the state is not advanced, so both
halves see the same perturbation) on a horizontally uniform rest state with
the seed inside one panel, three cells from its seams, on panel 0, for both
horizontal directions.

  python test_multirate_faceframe.py [cpu|cuda]
"""
import faulthandler
import math
import os
import sys

import torch

import test_multirate_ghosts as tg

TOL = 1.0e-13
GAMMA = 1.4
WATCHDOG_S = 600
WEIGHTS_PLUS = (2., -13., 47., 27., -3.)    # cells j-3 .. j+1 at the left face of cell j
WEIGHTS_MINUS = (-3., 27., 47., -13., 2.)   # cells j-2 .. j+2


def angles(alpha, beta):
    x, y = torch.tan(alpha), torch.tan(beta)
    C, D = torch.sqrt(1. + x * x), torch.sqrt(1. + y * y)
    return -x * y / (C * D), torch.sqrt(1. + x * x + y * y) / (C * D)


def upwind5(cell, weights, offsets, nf):
    out = 0.
    for w, o in zip(weights, offsets):
        out = out + w * cell(o, nf)
    return out / 60.


def reference(blk, v, e, a):
    """the four flux rows of direction a (0: x2, 1: x3) on the computable
    faces 3 .. N-3, x1 interior, from the perturbation e and the base state"""
    from snapy import kIDN, kIPR
    c = blk.module("coord")
    bufs = dict(blk.named_buffers())
    il, iu = c.il(), c.iu()
    ni = iu - il + 1
    w = v["hydro_w"].double().cpu()  # the reference is composed on the host
    bufs = {k: t.double().cpu() for k, t in bufs.items() if k.startswith("coord.")}
    rho = w[kIDN][..., il:iu + 1]
    p = w[kIPR][..., il:iu + 1]
    cs = torch.sqrt(GAMMA * p / rho)
    rhoc = rho * cs
    h = cs * cs / (GAMMA - 1.)
    x2v = bufs["coord.x2v"].double().view(1, -1, 1)
    x3v = bufs["coord.x3v"].double().view(-1, 1, 1)
    cos_c, sin_c = angles(x2v, x3v)
    # the cell sine and cosine against the coordinate's buffers
    nc3, nc2 = e.shape[1], e.shape[2]
    cc = bufs["coord.cosine_cell_kj"].double().reshape(nc3, nc2, 1)
    sc = bufs["coord.sine_cell_kj"].double().reshape(nc3, nc2, 1)
    assert float((cc - cos_c).abs().max()) < 1e-14 and float((sc - sin_c).abs().max()) < 1e-14
    dp = (GAMMA - 1.) * e[kIPR][..., il:iu + 1]
    m2 = e[1 + 1][..., il:iu + 1] / rho
    m3 = e[1 + 2][..., il:iu + 1] / rho
    s2 = sin_c * sin_c
    v2 = (m2 - m3 * cos_c) / s2      # raise: contravariant from covariant
    v3 = (m3 - m2 * cos_c) / s2
    q = rhoc * (v2 if a == 0 else v3)  # rho c v^a, the face sine comes at the face
    dim = 1 if a == 0 else 0
    N = e.shape[dim + 1]
    nf = N - 5

    def cell(t, off, nf=nf):
        return t.narrow(dim, 3 + off, nf)

    # the face angle: alpha at x2f (face 2) and beta at x3v, or alpha at x2v
    # and beta at x3f (face 3)
    if a == 0:
        cos_f, sin_f = angles(bufs["coord.x2f"].double().view(1, -1, 1).narrow(1, 3, nf), x3v)
        cf = bufs["coord.cosine_face2_kj"].double().reshape(nc3, nc2 + 1, 1).narrow(1, 3, nf)
    else:
        cos_f, sin_f = angles(x2v, bufs["coord.x3f"].double().view(-1, 1, 1).narrow(0, 3, nf))
        cf = bufs["coord.cosine_face3_kj"].double().reshape(nc3 + 1, nc2, 1).narrow(0, 3, nf)
    assert float((cf - cos_f).abs().max()) < 1e-14
    # w+- at the face: each characteristic reconstructed in its own direction
    # from dp and rho c v^a, the face sine applied at the face
    wp_f = upwind5(lambda o, n: cell(dp, o, n), WEIGHTS_PLUS, (-3, -2, -1, 0, 1), nf) \
        + sin_f * upwind5(lambda o, n: cell(q, o, n), WEIGHTS_PLUS, (-3, -2, -1, 0, 1), nf)
    wm_f = upwind5(lambda o, n: cell(dp, o, n), WEIGHTS_MINUS, (-2, -1, 0, 1, 2), nf) \
        - sin_f * upwind5(lambda o, n: cell(q, o, n), WEIGHTS_MINUS, (-2, -1, 0, 1, 2), nf)
    face_mean = lambda t: 0.5 * (cell(t, -1) + cell(t, 0))
    dp_star = 0.5 * (wp_f + wm_f)
    du_star = (wp_f - wm_f) * (0.5 / face_mean(rhoc))
    f_rho = face_mean(rho) * du_star
    f_e = face_mean(h) * f_rho
    f_n = dp_star * sin_f
    rows = {kIDN: f_rho, kIPR: f_e, (2 if a == 0 else 3): f_n, (3 if a == 0 else 2): torch.zeros_like(f_n)}
    return rows, dim, nf, il, ni


def wave(blk, v, a, like):
    """a right-moving acoustic wave of direction a in the local face frame,
    localised inside the panel (three cells from every seam): dp = A f,
    dm_normal = sin(theta_c) dp / c, the other momentum row 0"""
    from snapy import kIDN, kIPR
    c = blk.module("coord")
    bufs = dict(blk.named_buffers())
    x2v = bufs["coord.x2v"].double().cpu().view(1, -1, 1)
    x3v = bufs["coord.x3v"].double().cpu().view(-1, 1, 1)
    cos_c, sin_c = angles(x2v, x3v)
    half = math.pi / 4
    inner = ((x2v.abs() < half * 0.55) & (x3v.abs() < half * 0.55)).double()
    f = inner * (torch.cos(3. * x2v) * torch.cos(2. * x3v) * torch.exp(-(x2v ** 2 + x3v ** 2) / 0.1))
    e = torch.zeros_like(like)
    il, iu = c.il(), c.iu()
    rho = v["hydro_w"][kIDN].double().cpu()
    p = v["hydro_w"][kIPR].double().cpu()
    cs = torch.sqrt(GAMMA * p / rho)
    dp = 2.0e2 * f.expand_as(rho)
    e[kIPR] = (dp / (GAMMA - 1.)).to(like.device)
    e[2 + a] = (sin_c * dp / cs).to(like.device)
    return e


def interior_faces(t, dim, nf, il, ni):
    return t.narrow(dim, 3, nf).narrow(-1, il, ni)


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    mesh, blocks, mv = tg.build(1, dev)
    mesh.multirate_begin(mv)
    fails = 0
    for a in (0, 1):
        es = [wave(blk, v, a, v["hydro_u"]) if tg.panel_of(blk, i) == 0 else torch.zeros_like(v["hydro_u"])
              for i, (blk, v) in enumerate(zip(blocks, mv))]
        mesh.multirate_exchange(es)
        mesh.multirate_substep(es, 0.0)   # the flux of the state, both halves
        for i, (blk, v) in enumerate(zip(blocks, mv)):
            if tg.panel_of(blk, i) != 0:
                continue
            rows, dim, nf, il, ni = reference(blk, v, es[i].double().cpu(), a)
            got = blk.multirate_flux(a).double().cpu()
            normal_scale = float(rows[2 if a == 0 else 3].abs().max())
            for r, ref in rows.items():
                g = interior_faces(got[r], dim, nf, il, ni)
                scale = max(float(ref.abs().max()), float(g.abs().max()))
                if r == (3 if a == 0 else 2):  # the tangential row: zero, against the normal row's scale
                    scale = normal_scale
                err = float((g - ref).abs().max()) / scale if scale > 0 else 0.
                ok = err <= TOL
                fails += int(not ok)
                print(f"face frame: direction x{a + 2}, flux row {r}: max rel diff {err:.3e} "
                      f"(scale {scale:.3e}) {'ok' if ok else 'FAIL'}", flush=True)
    faulthandler.cancel_dump_traceback_later()
    print("PASSED" if fails == 0 else f"FAILED ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
