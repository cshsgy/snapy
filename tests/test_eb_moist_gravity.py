"""Embedded gravity with the moist equations of state (ideal-moist, moist-mixture).

The well-balanced reference of embedded gravity is a dry isothermal
hydrostatic state. Vapor and condensates are departures from it.

1. A moist EOS with zero vapor reproduces the dry ideal-gas run to round-off,
   on cut cells, with implicit-scheme 0, 1 and 9.
2. A column at rest with uniform vapor over a height field stays at rest to
   truncation level, and the spurious speed converges with resolution, on
   regular and on cut cells.
3. The dry reference itself stays at rest to round-off with a moist EOS,
   including a dry u0 offset (the reference energy comes from the EOS).
4. The terrain wall pressure is recovered from the vertical momentum budget
   when the composition varies along the wall.
5. dynamics/eb-background-temperature falls back to reference-state Tref.
6. Uniform vapor whose total density and pressure equal the dry reference is
   a fixed point over a ridge: redistribution leaves the initial state alone
   and the column stays at rest to round-off (#407).

RED before the moist embedded-gravity change: the deck key is unknown and
the guard admits only dry ideal-gas dynamics.
"""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import snapy
import torch
import yaml

RGAS = 8.31446261815324
AIR = {"O": 0.42, "N": 1.56, "Ar": 0.01}
VAPOR = {"name": "H2O", "composition": {"H": 2, "O": 1}, "cv_R": 1.534301, "u0_R": 0.0}
CLOUD = {"name": "H2O(l)", "composition": {"H": 2, "O": 1}, "cv_R": 7.52031,
         "u0_R": -6786.6602}
T0, P0, G = 250.0, 1.0e5, 9.81


def deck(directory, eos, *, nx1=24, nx2=32, scheme=0, solver="hllc", half_width=2400.0,
         background=True, height=2400.0, weight=0.02897025, temp=T0, dry_u0=None):
    moist = eos != "ideal-gas"
    dynamics = {
        "conversion-order": 2,
        "flux-covariance": False,
        "x1-mass-covariance": False,
        "riemann-solver": {"type": solver},
        "reconstruct": {
            d: {"type": "weno5", "shock": False, "scale": False}
            for d in ("vertical", "horizontal")
        },
        "equation-of-state": {"type": eos, "limiter": False},
    }
    if moist and background:
        # The thermodynamic reference stays 0; the gravity background is T0.
        dynamics["eb-background-temperature"] = temp
    if not moist:
        dynamics["equation-of-state"].update({"gammad": 1.4, "weight": weight})
    if eos == "moist-mixture":
        dynamics["equation-of-state"].update({"max-iter": 20, "ftol": 1.0e-12})
    cfg = {
        "reference-state": {"Tref": 0.0 if moist and background else temp, "Pref": P0},
        "species": [dict({"name": "dry", "composition": AIR, "cv_R": 2.5},
                         **({"u0_R": dry_u0} if dry_u0 is not None else {}))]
        + ([VAPOR, CLOUD] if moist else []),
        "geometry": {
            "type": "cartesian",
            "bounds": {"x1min": 0.0, "x1max": height, "x2min": -half_width,
                       "x2max": half_width, "x3min": 0.0, "x3max": 1.0},
            "cells": {"nx1": nx1, "nx2": nx2, "nx3": 1, "nghost": 3},
        },
        "forcing": {"const-gravity": {"grav1": -G}},
        "dynamics": dynamics,
        "boundary-condition": {
            "external": {f"x{i}-{s}": "reflecting" for i in range(1, 4)
                         for s in ("inner", "outer")}
        },
        "integration": {"type": "rk3", "implicit-scheme": scheme, "cfl": 0.45},
    }
    if moist:
        # declares the vapor and its condensate; the last stage adjusts them
        cfg["reactions"] = [{"equation": "H2O <=> H2O(l)", "type": "nucleation",
                             "rate-constant": {"formula": "h2o_bryan"}}]
    path = Path(directory) / f"{eos}-{nx1}-{scheme}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(str(path)))


def terrain(block, half_width, *, flat=False):
    coord = block.module("coord")
    z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
    _, xx = torch.meshgrid(y, x, indexing="ij")
    if flat:
        surface = torch.zeros_like(xx)  # the domain floor: every cell regular
    else:
        surface = 215.0 + 137.0 * torch.cos(math.pi * xx / half_width)
    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(surface, z, x, y)
    block.set_embedded_boundary(eb)
    return eb


def step(block, fields, steps, dt=None):
    stages = len(block.module("intg").stages)
    for _ in range(steps):
        h = dt if dt else block.max_time_step(fields)
        for stage in range(stages):
            block.forward(fields, h, stage)
        assert block.check_redo(fields) == 0
        block.inc_cycle()


def check_zero_vapor(directory, eos, scheme):
    """Zero vapor and condensate: the moist run is the dry ideal-gas run."""
    half_width = 24000.0 if scheme else 2400.0
    moist = deck(directory, eos, scheme=scheme, half_width=half_width)
    rd = RGAS / moist.module("hydro.eos").species_weight()
    # the dry ideal-gas run with the moist deck's dry molecular weight
    dry = deck(directory, "ideal-gas", scheme=scheme, half_width=half_width,
               weight=moist.module("hydro.eos").species_weight())
    assert RGAS / dry.module("hydro.eos").species_weight() == rd
    states = []
    for block in (dry, moist):
        eb = terrain(block, half_width)
        interior = block.part((0, 0, 0), False)[1:]
        alpha = eb.volume_fraction[interior]
        assert (alpha == 0).any() and 0 < alpha[alpha > 0].min() < 0.2
        zc = eb.cell_centroid[0]
        w = torch.zeros_like(block.buffer("hydro.D"))
        w[snapy.kIPR] = P0 * torch.exp(-G * zc / (rd * T0))
        w[snapy.kIDN] = w[snapy.kIPR] / (rd * T0)
        w[snapy.kIV1] = 2.0 * torch.sin(math.pi * zc / 2400.0)
        w[snapy.kIV2] = 3.0 * torch.cos(math.pi * zc / 2400.0)
        fields, _ = block.initialize({"hydro_w": w})
        step(block, fields, 3 if scheme else 10, 1.5 if scheme else 0.05)
        u = fields["hydro_u"][(slice(None), *interior)]
        if block is moist:
            assert u.shape[0] == snapy.kICY + 2
            assert torch.equal(u[snapy.kICY:], torch.zeros_like(u[snapy.kICY:]))
        states.append((u[: snapy.kICY][:, alpha > 0], alpha))
    (a, _), (b, _) = states
    # per conserved row, relative to the row's magnitude (IV3 stays zero)
    diff, scale = (a - b).abs().amax(1), a.abs().amax(1)
    assert torch.equal(diff[scale == 0], scale[scale == 0])
    error = (diff[scale > 0] / scale[scale > 0]).max().item()
    print(f"zero vapor {eos} scheme={scheme}: max relative difference to dry "
          f"ideal-gas {error:.3e}")
    assert error < 1.0e-12, error
    return error


def check_dry_reference_at_rest(directory, eos, scheme, dry_u0):
    """The dry isothermal reference itself is a fixed point to round-off.

    energy0 comes from the EOS, so a dry u0 offset (moist-mixture) is part of
    the reference energy and the departure of a column at rest is zero.
    """
    half_width = 24000.0 if scheme else 2400.0
    block = deck(directory, eos, scheme=scheme, half_width=half_width, dry_u0=dry_u0)
    eb = terrain(block, half_width)
    interior = block.part((0, 0, 0), False)[1:]
    alpha = eb.volume_fraction[interior]
    rd = RGAS * block.module("hydro.eos.thermo").buffer("inv_mu")[0].item()
    zc = eb.cell_centroid[0]
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIPR] = P0 * torch.exp(-G * zc / (rd * T0))
    w[snapy.kIDN] = w[snapy.kIPR] / (rd * T0)
    fields, _ = block.initialize({"hydro_w": w})
    step(block, fields, 3 if scheme else 30, 1.5 if scheme else None)
    u = fields["hydro_u"][(slice(None), *interior)]
    speed = (u[snapy.kIV1:snapy.kIV1 + 3] / u[snapy.kIDN]).abs()[:, alpha > 0].max().item()
    print(f"dry reference at rest {eos} dry u0_R={dry_u0} scheme={scheme}: "
          f"max speed {speed:.3e}")
    assert speed < 1.0e-9, speed
    return speed


def rest_speed(directory, eos, nx1, *, flat, q=0.01, temp=300.0, scheme=0, analog=0.0):
    """Max speed after a fixed time for uniform vapor at rest over a height field.

    The isothermal column at 300 K with q = 0.01 is subsaturated, so the
    saturation adjustment leaves the vapor in place.
    """
    # The wider columns admit a vertical acoustic Courant number above one.
    half_width = 24000.0 if scheme else 2400.0
    block = deck(directory, eos, nx1=nx1, nx2=4 * nx1 // 3, half_width=half_width,
                 scheme=scheme, temp=temp)
    eb = terrain(block, half_width, flat=flat)
    interior = block.part((0, 0, 0), False)[1:]
    alpha = eb.volume_fraction[interior]
    if flat:
        assert torch.equal(alpha, torch.ones_like(alpha))
    else:
        assert (alpha == 0).any() and ((alpha > 0) & (alpha < 1)).any()
    if eos == "ideal-gas":
        # the dry analog: a dry column whose scale height is the moist one's
        rm = RGAS / block.module("hydro.eos").species_weight() * (1 + q * analog)
        q = 0.0
    else:
        inv_mu = block.module("hydro.eos.thermo").buffer("inv_mu")
        rd, rv = RGAS * inv_mu[0].item(), RGAS * inv_mu[1].item()
        rm = (1 - q) * rd + q * rv  # moist isothermal column, uniform q
    zc = eb.cell_centroid[0]
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIPR] = P0 * torch.exp(-G * zc / (rm * temp))
    w[snapy.kIDN] = w[snapy.kIPR] / (rm * temp)
    if q:
        w[snapy.kICY] = q
    fields, _ = block.initialize({"hydro_w": w})
    end, time = 20.0, 0.0
    stages = len(block.module("intg").stages)
    while time < end:
        dt = min(block.max_time_step(fields) if not scheme else 1.5, end - time)
        for stage in range(stages):
            block.forward(fields, dt, stage)
        assert block.check_redo(fields) == 0
        block.inc_cycle()
        time += dt
    u = fields["hydro_u"][(slice(None), *interior)]
    rho = u[snapy.kIDN]
    if eos != "ideal-gas":
        assert torch.equal(u[snapy.kICY + 1], torch.zeros_like(u[snapy.kICY + 1]))
        rho = rho + u[snapy.kICY]
    fluid = alpha > 0
    momentum = u[snapy.kIV1:snapy.kIV1 + 3]
    vmax = (momentum / rho).abs()[:, fluid].max().item()
    # mass-weighted rms speed, sqrt(2 KE / M) over fluid volumes
    ke = (alpha * momentum.square().sum(0) / rho)[fluid].sum()
    rms = math.sqrt((ke / (alpha * rho)[fluid].sum()).item())
    return rms, vmax


def check_rest_convergence(directory, eos, flat):
    runs = [rest_speed(directory, eos, n, flat=flat) for n in (12, 24, 48)]
    rms, vmax = zip(*runs)
    # Rm / Rd - 1 per unit q, from the moist deck's own weights
    inv_mu = deck(directory, eos).module("hydro.eos.thermo").buffer("inv_mu")
    analog = (inv_mu[1] / inv_mu[0]).item() - 1.0
    dry = [rest_speed(directory, "ideal-gas", n, flat=flat, analog=analog)[0]
           for n in (12, 24, 48)]
    rates = [math.log2(a / b) for a, b in zip(rms, rms[1:])]
    kind = "regular" if flat else "cut"
    print(f"uniform vapor rest {eos} {kind} cells, t=20 s, nx1=12,24,48: "
          f"rms speed {[f'{s:.3e}' for s in rms]} (rates "
          f"{[f'{r:.2f}' for r in rates]}), max speed {[f'{s:.3e}' for s in vmax]}; "
          f"dry analog rms speed {[f'{s:.3e}' for s in dry]}")
    # Truncation level: the dry isothermal reference is not the moist column's
    # (its scale height differs by (Rm - Rd) / Rd = 0.6 %), so the initial
    # imbalance is O(dx) and converges; it stays well above round-off.
    assert all(1.0e-10 < s < 5.0e-3 for s in rms), rms
    assert max(vmax) < 2.0e-2, vmax
    assert min(rates) > 0.9, rates
    # The moist path adds no imbalance beyond its background scale height:
    # a dry column with the same scale-height mismatch moves as much.
    assert all(m < 1.1 * d for m, d in zip(rms, dry)), (rms, dry)
    if flat:
        assert min(math.log2(a / b) for a, b in zip(vmax, vmax[1:])) > 0.9, vmax
    return rms, rates, vmax


def check_rest_implicit(directory, eos, scheme):
    rms, vmax = rest_speed(directory, eos, 24, flat=False, scheme=scheme)
    print(f"uniform vapor rest {eos} cut cells scheme={scheme}, nx1=24: "
          f"rms speed {rms:.10e}, max speed {vmax:.10e}")
    assert rms < 5.0e-3 and vmax < 2.0e-2, (rms, vmax)


def check_moist_column_at_reference_rest(directory, eos, scheme, q):
    """#407: uniform vapor whose total density and pressure are the dry
    reference's at the centroids, over an Agnesi ridge.

    Redistribution must leave the initial state unchanged, and the column
    must stay at rest to round-off on cut and regular cells.
    """
    half_width = 24000.0 if scheme else 12000.0
    block = deck(directory, eos, nx1=24, nx2=48, scheme=scheme, half_width=half_width,
                 height=6000.0, temp=300.0)
    z, x, y = [block.module("coord").buffer(f"x{i}f") for i in (1, 2, 3)]
    _, xx = torch.meshgrid(y, x, indexing="ij")
    surface = 600.0 / (1.0 + (xx / 2000.0) ** 2)
    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(surface, z, x, y)
    block.set_embedded_boundary(eb)
    interior = block.part((0, 0, 0), False)[1:]
    alpha = eb.volume_fraction[interior]
    fluid = alpha > 0
    assert ((alpha > 0) & (alpha < 0.01)).any()
    rd = RGAS * block.module("hydro.eos.thermo").buffer("inv_mu")[0].item()
    zc = eb.cell_centroid[0]
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIPR] = P0 * torch.exp(-G * zc / (rd * 300.0))
    w[snapy.kIDN] = w[snapy.kIPR] / (rd * 300.0)
    w[snapy.kICY] = q
    w0 = w[(slice(None), *interior)].clone()
    fields, _ = block.initialize({"hydro_w": w})
    wi = fields["hydro_w"][(slice(None), *interior)]
    dp = ((wi[snapy.kIPR] / w0[snapy.kIPR] - 1).abs())[fluid].max().item()
    dq = (wi[snapy.kICY] - q).abs()[fluid].max().item()
    step(block, fields, 5 if scheme else 40, 1.5 if scheme else None)
    u = fields["hydro_u"][(slice(None), *interior)]
    rho = u[snapy.kIDN] + u[snapy.kICY:].sum(0)
    speed = (u[snapy.kIV1:snapy.kIV1 + 3].square().sum(0).sqrt()
             / torch.where(fluid, rho, 1.0))[fluid].max().item()
    print(f"moist column at the dry reference {eos} scheme={scheme} q={q} "
          f"ridge: initial |dp|/p {dp:.3e}, |dq| {dq:.3e}; max speed {speed:.3e}")
    assert dp < 1.0e-13 and dq < 1.0e-13 and speed < 1.0e-10, (dp, dq, speed)
    return speed


def check_wall_pressure_moist(directory, eos, curvature):
    """Recover the wall pressure with composition varying along the wall."""
    block = deck(directory, eos)
    z, x, y = [block.module("coord").buffer(f"x{i}f") for i in (1, 2, 3)]
    j = x.numel() // 2
    xm = 0.5 * (x[j] + x[j + 1])
    height = 37.0 + 0.5 * curvature * ((x - xm).square() - (x[j] - xm).square())
    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(
        height.expand(y.numel(), -1), z, x, y)
    block.set_embedded_boundary(eb)
    rd = RGAS * block.module("hydro.eos.thermo").buffer("inv_mu")[0].item()
    rt = rd * T0
    wind, drho, wall_pi = 20.0, 0.03, 12.0
    rho_wall = P0 * math.exp(-G * 37.0 / rt) / rt + drho
    b = -G * drho - rho_wall * wind**2 * curvature
    lo, hi = (z[:-1] - 37.0).clamp_min(0), (z[1:] - 37.0).clamp_min(0)
    s1, s2 = (lo + hi) / 2, (lo.square() + lo * hi + hi.square()) / 3
    base = P0 * torch.exp(-G * eb.cell_centroid[0] / rt)
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIDN] = base / rt + drho  # total density
    w[snapy.kIV2] = wind
    w[snapy.kIPR] = base + wall_pi + b * s1 + 0.0001 * s2
    # vapor mass fraction varies along the wall (in x2), not with height
    xc = eb.cell_centroid[1]
    w[snapy.kICY] = 0.01 + 0.008 * torch.sin(2 * math.pi * xc / 4800.0)
    fields, _ = block.initialize({"hydro_w": w})
    i = int(torch.searchsorted(z, 37.0)) - 1
    dt, k = 0.01, 0
    before = fields["hydro_u"][snapy.kIV1, k, j, i].item()
    block.forward(fields, dt, 0)
    after = fields["hydro_u"][snapy.kIV1, k, j, i].item()
    flux = block.buffer("hydro.F1")[snapy.kIV1, k, j, i + 1].item()
    depth = z[i + 1].item() - 37.0
    p0top = P0 * math.exp(-G * z[i + 1].item() / rt)
    recovered = depth * ((after - before) / dt + G * drho) + flux - p0top
    print(f"{eos} curvature={curvature:g}, composition varying along the wall: "
          f"recovered wall perturbation={recovered:.10f} Pa")
    assert abs(recovered - wall_pi) < 1.0e-7, recovered
    return recovered


EOS = ("ideal-moist", "moist-mixture")


class MoistEmbeddedGravityTest(unittest.TestCase):
    def setUp(self):
        self._dir = TemporaryDirectory()
        self.dir = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def test_zero_vapor_matches_dry(self):
        for eos in EOS:
            for scheme in (0, 1, 9):
                with self.subTest(eos=eos, scheme=scheme):
                    check_zero_vapor(self.dir, eos, scheme)

    def test_dry_reference_stays_at_rest(self):
        for eos, u0 in (("ideal-moist", None), ("moist-mixture", None),
                        ("moist-mixture", 300.0)):
            for scheme in (0, 1, 9):
                with self.subTest(eos=eos, dry_u0=u0, scheme=scheme):
                    check_dry_reference_at_rest(self.dir, eos, scheme, u0)

    def test_background_temperature_key_falls_back_to_tref(self):
        def run(path_cfg):
            path = self.dir / "key.yaml"
            path.write_text(yaml.safe_dump(path_cfg))
            block = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(str(path)))
            eb = terrain(block, 2400.0)
            rd = RGAS / block.module("hydro.eos").species_weight()
            w = torch.zeros_like(block.buffer("hydro.D"))
            w[snapy.kIPR] = P0 * torch.exp(-G * eb.cell_centroid[0] / (rd * 260.0))
            w[snapy.kIDN] = w[snapy.kIPR] / (rd * 260.0)
            fields, _ = block.initialize({"hydro_w": w})
            step(block, fields, 5, 0.05)
            return block, fields["hydro_u"]

        deck(self.dir, "ideal-gas")
        dry = yaml.safe_load((self.dir / "ideal-gas-24-0.yaml").read_text())
        # A dry deck without the key uses Tref: the same run as the key = Tref.
        a, ua = run(dry)
        self.assertEqual(a.options.hydro().eb_background_temperature(), 0.0)
        dry["dynamics"]["eb-background-temperature"] = T0
        b, ub = run(dry)
        self.assertEqual(b.options.hydro().eb_background_temperature(), T0)
        self.assertTrue(torch.equal(ua, ub))
        # The key overrides Tref: a different background is a different run.
        dry["dynamics"]["eb-background-temperature"] = 260.0
        _, uc = run(dry)
        self.assertFalse(torch.equal(ua, uc))
        # A moist deck whose Tref is the thermodynamic 0 needs the key.
        deck(self.dir, "ideal-moist", background=False)
        moist = yaml.safe_load((self.dir / "ideal-moist-24-0.yaml").read_text())
        moist["reference-state"]["Tref"] = 0.0
        with self.assertRaisesRegex(RuntimeError, "eb-background-temperature"):
            run(moist)

    def test_uniform_vapor_rest_converges(self):
        for eos in EOS:
            for flat in (True, False):
                with self.subTest(eos=eos, flat=flat):
                    check_rest_convergence(self.dir, eos, flat)

    def test_uniform_vapor_rest_implicit(self):
        for scheme in (1, 9):
            with self.subTest(scheme=scheme):
                check_rest_implicit(self.dir, "ideal-moist", scheme)

    def test_moist_column_at_reference_stays_at_rest(self):
        # q = 0 and a flat floor are covered by test_dry_reference_stays_at_rest
        # and test_uniform_vapor_rest_converges.
        cases = [("ideal-moist", 0), ("moist-mixture", 0), ("ideal-moist", 1),
                 ("ideal-moist", 9)]
        for eos, scheme in cases:
            with self.subTest(eos=eos, scheme=scheme):
                check_moist_column_at_reference_rest(self.dir, eos, scheme, 0.01)

    def test_wall_pressure_composition_varies_along_wall(self):
        for eos in EOS:
            for curvature in (0.0, 0.00002):
                with self.subTest(eos=eos, curvature=curvature):
                    check_wall_pressure_moist(self.dir, eos, curvature)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
