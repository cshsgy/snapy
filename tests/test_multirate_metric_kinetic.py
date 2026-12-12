#!/usr/bin/env python3
"""The fb forward's linearised kinetic metric source (ADI thread 1796305540,
the corner-cell metric probe).

On the gnomonic panels the hydro's lateral metric source on a tangential
momentum row is metric x (p + rho v_t^2 sin^2 theta), v_t the other tangential
velocity. The fb fast operator carries the pressure part (dp S_n, S_n the same
metric coefficient: the covariant unit normal at a face is (sin theta, 0)) but
not the kinetic part, which sits in the slow state frozen through the
substeps; its first-order response to the fast momentum deviation, 2 rho v_bar
dv sin^2 theta, is left out. On the 48-cell tall column with a 95 m/s jet that
omission is 30-40 % of the pressure metric term at the panel corner and (1,1)
columns and 1e-5 in a panel interior.

With SNAPY_MULTIRATE_METRIC_KINETIC=1 the fb forward adds that term. The test:
one fb substep on the sixpanel deck with a zonal jet from the same deviation
with the knob off and on; the change of the tangential momentum rows must
equal, per interior cell, tau x metric x 2 rho v_bar dv sin^2 theta with rho
and v_bar the frozen step state (multirate.rho, the hydro's prim velocities),
dv the deviation's velocity raised at the cell and metric the coordinate's
x_ov_rD_kji / y_ov_rC_kji, to round-off; and at rest (no jet) the knob must
change nothing.

  python test_multirate_metric_kinetic.py [cpu|cuda]
"""
import faulthandler
import os
import sys
import tempfile

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_multirate_fb_corners as C  # noqa: E402
from test_multirate_seam_substep import deviation  # noqa: E402

WATCHDOG_S = 900
N = 6
WIND = 50.
TOL = 1e-10


def build(device, wind):
    from snapy import Mesh, MeshOptions
    from gate import isothermal_state, panel_of
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(C.deck(4, {"substeps": N, "fast-operator": "fb"}), f)
    f.close()
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    blocks = list(mesh.blocks)
    os.environ.setdefault("SNAPY_BLOCKS_PER_PROCESS", str(len(blocks)))
    mv = []
    for i, blk in enumerate(blocks):
        blk.to(torch.device(device), torch.float64)
        w = dict(blk.named_buffers())["hydro.D"].detach().clone().zero_()
        isothermal_state(blk, w, panel_of(blk, i), smooth=False, wind=wind)
        mv.append({"hydro_w": w})
    mv, _ = mesh.initialize(mv)
    mesh.set_cycle(1)
    return mesh, blocks, mv


def substep(device, wind, knob):
    """one fb substep from the deviation pattern; returns per block (e_in, e_out, w0, rho_bar, coord)"""
    os.environ["SNAPY_MULTIRATE_METRIC_KINETIC"] = knob  # read by the multirate constructor
    try:
        mesh, blocks, mv = build(device, wind)
    finally:
        del os.environ["SNAPY_MULTIRATE_METRIC_KINETIC"]
    mesh.multirate_begin(mv)
    w0 = [v["hydro_w"].detach().double().clone() for v in mv]
    es = [deviation(blk, v) for blk, v in zip(blocks, mv)]
    e_in = [e.clone() for e in es]
    tau = 0.2 * float(mesh.max_time_step(mv))
    mesh.multirate_substep(es, tau)
    out = []
    for i, blk in enumerate(blocks):
        out.append((e_in[i], es[i].double().clone(), w0[i], blk.state_storage("multirate.rho").double().clone(), blk))
    return tau, out


def expected(tau, e_in, w0, rho_bar, blk, a):
    """tau x metric x 2 rho_bar v_bar dv sin^2 theta on the interior, for direction a"""
    from snapy import kIV1, kIV2, kIV3
    from snapy.coord import coord_vec_raise_
    c = blk.module("coord")
    kl, ku, jl, ju, il, iu = c.kl(), c.ku(), c.jl(), c.ju(), c.il(), c.iu()
    ni = iu - il + 1
    dv = e_in[kIV1:kIV3 + 1, :, :, il:il + ni].double().clone() / rho_bar
    cos = c.buffer("cosine_cell_kj").double().expand_as(dv[0]).contiguous()
    coord_vec_raise_(dv, cos)
    other = 2 if a == 0 else 1      # v3 on the x2 row, v2 on the x3 row
    vbar = w0[kIV3 if a == 0 else kIV2][:, :, il:il + ni]
    metric = c.buffer("x_ov_rD_kji" if a == 0 else "y_ov_rC_kji").double()[:, :, il:il + ni]
    sin2 = 1. - cos * cos
    full = tau * metric * 2. * rho_bar * vbar * dv[other] * sin2
    return full[kl:ku + 1, jl:ju + 1, :]


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("SKIPPED: no CUDA")
        return 0
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    from snapy import kIV2, kIV3
    tau, off = substep(device, WIND, "0")
    _, on = substep(device, WIND, "1")
    worst, scale = 0., 0.
    for (e_in, e_off, w0, rho_bar, blk), (_, e_on, _, _, _) in zip(off, on):
        c = blk.module("coord")
        kl, ku, jl, ju, il, iu = c.kl(), c.ku(), c.jl(), c.ju(), c.il(), c.iu()
        for a, row in ((0, kIV2), (1, kIV3)):
            got = (e_on - e_off)[row][kl:ku + 1, jl:ju + 1, il:iu + 1]
            want = expected(tau, e_in, w0, rho_bar, blk, a).to(got)
            s = float(want.abs().max())
            scale = max(scale, s)
            worst = max(worst, float((got - want).abs().max()) / max(s, 1e-300))
    print(f"metric kinetic: knob on - off vs tau x metric x 2 rho v dv sin^2: max rel error {worst:.3e} "
          f"(tol {TOL:.0e}; the term's scale {scale:.3e})")
    assert scale > 0., "the kinetic term vanished on the jet deck"
    assert worst <= TOL, f"the knob's change differs from the formula: {worst:.3e} > {TOL:.0e}"
    _, off0 = substep(device, 0., "0")
    _, on0 = substep(device, 0., "1")
    rest = max(float((b[1] - a[1]).abs().max()) for a, b in zip(off0, on0))
    print(f"metric kinetic: at rest the knob changes the substep by {rest:.3e} (must be 0)")
    assert rest == 0., f"the knob changed a resting substep by {rest:.3e}"
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
