"""Doyle–Skamarock (2005) linear hydrostatic mountain wave, section 1.
Run this script from a fresh output directory, then repeat with --height 0
in a second directory for the flat control. Pass both directories to compare.py.

The dry flow starts in isothermal equilibrium with a uniform horizontal wind.
A perturbation Rayleigh sponge occupies the upper 10 km. The lateral and upper
boundaries use Snapy's characteristic outflow. Heights are in metres.
https://www2.mmm.ucar.edu/projects/srnwp_tests/2d_mountain_waves/2d_mountain_waves.html
"""

import argparse
import math
from pathlib import Path

import numpy as np
import snapy
import torch


class UpperSponge(torch.nn.Module):
    """Relax conservative perturbations toward the undisturbed inflow aloft."""

    def __init__(self, rate, background):
        super().__init__()
        self.register_buffer("rate", rate)
        self.register_buffer("background", background)

    def forward(
        self, fields: dict[str, torch.Tensor], dt: float, stage: int
    ) -> dict[str, torch.Tensor]:
        return {"hydro_du": dt * self.rate * (self.background - fields["hydro_u"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=float, default=1.0, help="ridge height (m)")
    parser.add_argument("--end", type=float, default=15000.0, help="end time (s)")
    parser.add_argument(
        "--deck", type=Path, default=Path(__file__).with_name("mountain.yaml")
    )
    args = parser.parse_args()
    opts = snapy.MeshBlockOptions.from_yaml(str(args.deck))
    block = snapy.MeshBlock(opts)
    coord = block.module("coord")
    z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
    _, xx = torch.meshgrid(y, x, indexing="ij")
    terrain = snapy.EmbeddedBoundaryGeometry.from_height_field(
        args.height / (1.0 + (xx / 10000.0) ** 2), z, x, y
    )
    block.set_embedded_boundary(terrain)
    interior = block.part((0, 0, 0), False)[1:]
    fraction = terrain.volume_fraction[interior]
    rd = 8.31446261815324 / block.module("hydro.eos").species_weight()
    print(
        f"cut cells {int(((fraction > 0) & (fraction < 1)).sum())}, "
        f"min fraction {float(fraction[fraction > 0].min())}, R={rd}",
        flush=True,
    )
    w = torch.zeros_like(block.buffer("hydro.D"))
    zc = terrain.cell_centroid[0]
    w[snapy.kIPR] = 100000.0 * torch.exp(-9.81 * zc / (rd * 250.0))
    w[snapy.kIDN] = w[snapy.kIPR] / (rd * 250.0)
    w[snapy.kIV2] = 20.0
    fields, time = block.initialize({"hydro_w": w})
    rate = (
        0.01
        * torch.sin(0.5 * math.pi * ((zc - 20000.0) / 10000.0).clamp(0.0, 1.0)).square()
    )
    sponge = Path("upper_sponge.pt")
    torch.jit.script(UpperSponge(rate, fields["hydro_u"].clone())).save(str(sponge))
    block.set_user_stage_forcings([str(sponge)])
    stages = len(block.module("intg").stages)
    steps = retries = 0

    def host(a):
        return a[interior].squeeze(0).T.contiguous().numpy()

    for target in sorted({0.0, args.end, *np.arange(1500.0, args.end, 1500.0)}):
        while time < target and not block.stop_requested():
            dt = min(block.max_time_step(fields), target - time)
            if not math.isfinite(dt) or dt <= 0:
                raise RuntimeError(f"invalid time step at {time} s")
            for stage in range(stages):
                block.forward(fields, dt, stage)
            redo = block.check_redo(fields)
            if redo < 0:
                raise RuntimeError(f"retry budget exhausted at {time} s")
            if redo:
                retries += 1
                continue
            time += dt
            steps += 1
            block.inc_cycle()
        if time < target:  # stopped by a signal (#510): no output for a target not reached
            print(f"stopped by a signal at t={time:g} s after {steps} steps", flush=True)
            break
        block.make_outputs(fields, time)
        state = fields["hydro_w"]
        np.savez_compressed(
            f"state-{target:g}.npz",
            x=host(terrain.cell_centroid[1]),
            z=host(zc),
            fraction=host(terrain.volume_fraction),
            w=host(state[snapy.kIV1]),
            u=host(state[snapy.kIV2]),
            p=host(state[snapy.kIPR]),
            rho=host(state[snapy.kIDN]),
            time=time,
            steps=steps,
            retries=retries,
            R=rd,
        )
        print(
            f"t={time:g} s, steps={steps}, retries={retries}, "
            f"max |w|={np.max(np.abs(host(state[snapy.kIV1]))):.7g} m/s",
            flush=True,
        )
        if block.stop_requested():  # the target was reached in the step the signal landed in
            print(f"stopped by a signal at t={time:g} s after {steps} steps", flush=True)
            break
    block.finalize(fields, time)


if __name__ == "__main__":
    main()
