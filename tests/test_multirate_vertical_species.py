#!/usr/bin/env python3
"""The vertical fast update's x1 register carries the mass it moved (ADI
thread 1797066326), so the x1 tracer correction moves the species with it.

The column solve of integration/multirate/vertical moves mass over the relief
time tau_v = kappa dz_min / c per substep, while its x1 register is read as a
flux rate over the substep tau: the loop averages it over the substeps and the
tracer correction applies the average over c_i dt. Unscaled, the species were
moved tau / tau_v times the dry mass the solve moved; on D1b at kappa 2 that is
50-100x, the receiving cell filled with vapour while its density was unchanged,
its dry density went negative and the stage's implicit solve clamped it across
every column the update touched (the kappa-2 stage-2 flood). At kappa 0 (the
whole-substep solve) the two agree and nothing showed.

The test, on the moist slab of test_multirate_species_rows at rest with a
uniform vapour mixing ratio: one fb substep from a deviation with a horizontal
momentum pattern (so the backward half gives the loop a rho', E' that varies
in x1), on a mesh with the vertical update and on one without. The difference
of the two density rows is the vertical update's mass change; tau times the
x1 divergence of the register multirate.avg1 must equal it to round-off, at
kappa 0 and at kappa 0.02 (a relief time below the substep, D1b's regime: RED
there before the fix, GREEN at kappa 0 throughout).

  python test_multirate_vertical_species.py [cpu|cuda]
"""
import faulthandler
import math
import os
import sys
import tempfile

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_multirate_species_rows as S  # noqa: E402

WATCHDOG_S = 900
TOL = 1e-10
Q0 = 0.01
AMP = 1.e-2    # the deviation's horizontal momentum, kg m^-2 s^-1
TAU_FRAC = 0.5  # the substep as a fraction of max_time_step
KAPPAS = ("0", "0.02")


def state(block):
    """uniform T, rho and vapour mixing ratio, no condensate, at rest"""
    from snapy import kICY, kIDN, kIPR
    eos, thermo = S.modules(block)
    buf = dict(block.named_buffers())
    u = buf["hydro.D"].clone().zero_()
    temp = torch.full_like(u[kIDN], 280.)
    rho = torch.full_like(u[kIDN], 1.2)
    y = torch.zeros_like(u[kICY:])
    y[0] = Q0
    ie = thermo.compute("VT->U", [thermo.compute("DY->V", [rho, y]), temp])
    u[kIDN] = rho * (1. - y.sum(0))
    u[kICY:] = rho * y
    u[kIPR] = ie
    return {"hydro_w": eos.compute("U->W", [u])}


def build(device, vertical):
    from snapy import Mesh, MeshOptions
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(S.deck({"substeps": 4, "fast-operator": "fb", "vertical": vertical}), f)
    f.close()
    mesh = Mesh(MeshOptions.from_yaml(f.name))
    os.unlink(f.name)
    blocks = list(mesh.blocks)
    for b in blocks:
        b.to(torch.device(device), torch.float64)
    mv, _ = mesh.initialize([state(b) for b in blocks])
    mesh.set_cycle(1)
    return mesh, blocks, mv


def deviation(blk, v):
    """zero but a horizontal momentum pattern that varies in x1: the backward half
    converges mass and energy in a column-dependent way"""
    from snapy import kIV2
    buf = dict(blk.named_buffers())
    e = torch.zeros_like(v["hydro_u"]).double()
    x1, x2 = buf["coord.x1v"].to(e), buf["coord.x2v"].to(e)
    X2, X1 = torch.meshgrid(x2, x1, indexing="ij")
    e[kIV2] = AMP * torch.sin(2 * math.pi * X2 / 2.e3) * torch.sin(math.pi * X1 / 1.e3)
    return e


def substep(device, vertical, kappa):
    from snapy import kIDN
    os.environ["SNAPY_MULTIRATE_VERTICAL_COURANT"] = kappa  # read when the step freezes
    try:
        mesh, blocks, mv = build(device, vertical)
        tau = TAU_FRAC * float(mesh.max_time_step(mv))
        mesh.multirate_begin(mv)
        es = [deviation(blk, v) for blk, v in zip(blocks, mv)]
        r = mesh.multirate_substep(es, tau)
        if r is not None:
            es = r
    finally:
        del os.environ["SNAPY_MULTIRATE_VERTICAL_COURANT"]
    out = []
    for blk, e in zip(blocks, es):
        coord = blk.module("coord")
        il, iu = coord.il(), coord.iu()
        sel = (slice(coord.kl(), coord.ku() + 1), slice(coord.jl(), coord.ju() + 1), slice(il, iu + 1))
        rec = {"drho": e[kIDN][sel].clone(), "tau": tau}
        if vertical:
            A = blk.state_storage("multirate.avg1").double()[kIDN]   # faces il .. il + ni, face f below cell f
            A1 = coord.face_area1().to(A)
            V = coord.cell_volume().to(A)
            div = (A1[..., il + 1:iu + 2] * A[..., il + 1:iu + 2] - A1[..., il:iu + 1] * A[..., il:iu + 1]) / V[..., il:iu + 1]
            rec["moved"] = -tau * div[sel[0], sel[1], :]
            rec["tau_v"] = float(blk.state_storage("multirate.tauv").double().flatten()[0])
        out.append(rec)
    return out


def main():
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("cuda not available; skipped")
        return
    torch.manual_seed(0)
    ok = True
    for kappa in KAPPAS:
        off = substep(device, False, kappa)
        on = substep(device, True, kappa)
        worst = 0.
        for a, b in zip(off, on):
            dv = b["drho"] - a["drho"]          # the vertical update's own mass change
            scale = float(dv.abs().max())
            assert scale > 0., "the vertical update moved no mass"
            worst = max(worst, float((b["moved"] - dv).abs().max()) / scale)
        tau, tau_v = on[0]["tau"], on[0]["tau_v"]
        print(f"vertical register: kappa {kappa}, tau {tau:.4e} s, tau_v {tau_v:.4e} s (tau_v/tau {tau_v / tau:.3e}): "
              f"max |tau div(avg1) + drho_v| / max |drho_v| {worst:.3e} (tol {TOL})", flush=True)
        ok = ok and worst <= TOL
    print("PASSED" if ok else "FAILED (the x1 register does not carry the mass the vertical update moved)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
