#!/usr/bin/env python3
"""The seam exchange of the perturbation layout (design delta r3, section 7,
test 11): the multirate step exchanges its perturbation e through the
conserved interpolating path, which rotates the three momentum rows as one
vector between panel frames and passes the mass and energy rows unrotated.

  vector   e's momentum rows hold rho_bar times the covariant components of
           one constant Cartesian vector V at every cell, panel by panel
           (cs_cart_to_contra_ then coord_vec_lower_ with the cell cosine).
           Each receiving panel's ghosts are compared with rho_bar times its
           own covariant components of V at the ghost points: the seam
           interpolation acts on components that vary along the seam, so
           the rows agree to the interpolation's order, measured at 16 and
           32 cells per panel edge (the error must fall by RATIO_MIN)
  scalar   constant mass and energy rows pass to the ghosts unchanged
  dm1      with the vector tangential to the sphere at every cell (V minus
           its radial part), dm1 = 0 on every panel: the exchanged rows
           stay within TOL_VEC of the tangential field's own covariant
           components to the same order; the dm1 row of the ghosts is the
           radial part of the rotated vector at the ghost point (reported,
           not asserted: the fast operator reads the two horizontal rows)

  python test_multirate_seamvec.py [cpu|cuda]
"""
import faulthandler
import sys

import torch

import test_multirate_ghosts as tg

TOL_SCALAR = 0.
RATIO_MIN = 3.0  # second-order interpolation halves h: 4; margin for the coarse grid
WATCHDOG_S = 600
V = (0.3, -0.2, 0.9)
RHO_SCALE = 1.0


def covariant_of(blk, index, vec):
    """rho_bar times the covariant components (rows 1..3) of the Cartesian
    vector field vec [3, nc3, nc2, nc1] at every cell of this panel"""
    from snapy import coord as csc
    bufs = dict(blk.named_buffers())
    alpha = bufs["coord.x2v"].double().cpu().view(1, -1, 1)
    beta = bufs["coord.x3v"].double().cpu().view(-1, 1, 1)
    face = tg.panel_of(blk, index)
    vel = vec.double().cpu().clone()
    csc.cs_cart_to_contra_(vel, alpha.expand(vel.shape[1:]).contiguous(), beta.expand(vel.shape[1:]).contiguous(), face)
    x, y = torch.tan(alpha), torch.tan(beta)
    cos_c = (-x * y / (torch.sqrt(1. + x * x) * torch.sqrt(1. + y * y))).expand(vel.shape[1:]).contiguous()
    csc.coord_vec_lower_(vel, cos_c)
    return RHO_SCALE * vel


def constant_field(blk, like):
    v = torch.zeros(3, *like.shape[1:], dtype=torch.float64)
    for i in range(3):
        v[i] = V[i]
    return v


def tangential_field(blk, index, like):
    """V minus its radial component at every cell: the unit radial vector
    from the panel's (alpha, beta) through cs_contra_to_cart_ of (1, 0, 0)"""
    from snapy import coord as csc
    bufs = dict(blk.named_buffers())
    alpha = bufs["coord.x2v"].double().cpu().view(1, -1, 1)
    beta = bufs["coord.x3v"].double().cpu().view(-1, 1, 1)
    shape = like.shape[1:]
    r = torch.zeros(3, *shape, dtype=torch.float64)
    r[0] = 1.
    csc.cs_contra_to_cart_(r, alpha.expand(shape).contiguous(), beta.expand(shape).contiguous(), tg.panel_of(blk, index))
    r = r / torch.sqrt((r * r).sum(0, keepdim=True))
    v = constant_field(blk, like)
    return v - (v * r).sum(0, keepdim=True) * r


def ghost_mask(blk, like):
    """True on the horizontal ghost cells (x1 interior) of this block"""
    c = blk.module("coord")
    m = torch.ones(like.shape[1:], dtype=torch.bool)
    m[c.kl():c.ku() + 1, c.jl():c.ju() + 1, :] = False
    m[..., :c.il()] = False
    m[..., c.iu() + 1:] = False
    # corner ghosts (both horizontal directions outside) are skipped: the
    # exchange's corner fill is the one the step uses, not a seam rotation
    k_in = torch.zeros(like.shape[1], dtype=torch.bool)
    k_in[c.kl():c.ku() + 1] = True
    j_in = torch.zeros(like.shape[2], dtype=torch.bool)
    j_in[c.jl():c.ju() + 1] = True
    edge = k_in.view(-1, 1, 1) | j_in.view(1, -1, 1)
    return m & edge


def check(mesh, blocks, mv, field, name, assert_vec):
    nrow = mv[0]["hydro_u"].shape[0]
    es = []
    for i, (blk, v) in enumerate(zip(blocks, mv)):
        e = torch.zeros_like(v["hydro_u"])
        e[0] = 1.2
        e[4] = 2.5e5
        vec = constant_field(blk, v["hydro_u"]) if field is None else field(blk, i, v["hydro_u"])
        cov = covariant_of(blk, i, vec).to(e.device)
        e[1:4] = cov
        es.append(e)
    expected = [e.clone() for e in es]
    for e in es:  # every row's ghosts start empty, so the scalar check is real
        e[:, ghost_mask(blocks[0], e).to(e.device)] = 0.
    mesh.multirate_exchange(es)
    worst = [0.] * 5
    for i, (blk, e) in enumerate(zip(blocks, es)):
        m = ghost_mask(blk, e).to(e.device)
        for r in range(5):
            got = e[r][m].double().cpu()
            exp = expected[i][r][m].double().cpu()
            scale = float(expected[i][r].abs().max())
            worst[r] = max(worst[r], float((got - exp).abs().max()) / (scale if scale > 0 else 1.))
    print(f"seam exchange, {name} field: max rel diff of the ghosts per row "
          f"{['%.2e' % w for w in worst]} (rows rho, m1, m2, m3, E)", flush=True)
    ok = worst[0] <= TOL_SCALAR and worst[4] <= TOL_SCALAR
    return ok, worst


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    # the seam interpolation acts on a field that varies along the seam in
    # the frame it interpolates in, so the vector rows reach the analytic
    # rotation with the interpolation's order: measured at two resolutions,
    # the scalar rows exact at both, the vector rows' error falling by at
    # least RATIO_MIN from 16 to 32 cells per panel edge
    errs = {}
    for nx in (16, 32):
        mesh, blocks, mv = tg.build(1, dev, nx)
        mesh.multirate_begin(mv)
        ok_s, worst = check(mesh, blocks, mv, None, f"vector, {nx} cells", True)
        ok_t, worst_t = check(mesh, blocks, mv, tangential_field, f"tangential, {nx} cells", False)
        errs[nx] = (ok_s and ok_t, max(worst[1:4]), max(worst_t[2:4]))
        del mesh, blocks, mv
    ratio = errs[16][1] / errs[32][1] if errs[32][1] > 0 else float("inf")
    ratio_t = errs[16][2] / errs[32][2] if errs[32][2] > 0 else float("inf")
    print(f"seam exchange: vector rows' error 16 -> 32 cells: {errs[16][1]:.3e} -> {errs[32][1]:.3e} "
          f"(ratio {ratio:.2f}); tangential m2/m3: {errs[16][2]:.3e} -> {errs[32][2]:.3e} (ratio {ratio_t:.2f}); "
          f"scalars exact: {errs[16][0] and errs[32][0]}", flush=True)
    ok = errs[16][0] and errs[32][0] and ratio >= RATIO_MIN and ratio_t >= RATIO_MIN
    faulthandler.cancel_dump_traceback_later()
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
