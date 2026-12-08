#!/usr/bin/env python3
"""Panel symmetry of the multirate fast operator (design delta r3, section 7,
test 4): the six equiangular gnomonic panels are congruent, so the same
perturbation placed at the same local (alpha, beta) on every panel of a
horizontally uniform rest state gives the same result after one substep,
cell by cell in local indices, to round-off (the frozen coefficients, the
metric and the face-frame transforms are built per panel from the same
formulas). The seed sits three cells inside the panel so that one substep
does not reach the seams; a difference between panels would come from a
panel-dependent transform or metric.

  python test_multirate_symmetry.py [cpu|cuda]
"""
import faulthandler
import sys

import torch

import test_multirate_ghosts as tg
import test_multirate_faceframe as tf

TOL = 1.0e-13
TAU = 20.0
WATCHDOG_S = 600


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 125
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    torch.set_num_threads(1)
    mesh, blocks, mv = tg.build(1, dev)
    # the rest state without the panel-0 bubble: uniform coefficients
    from snapy import kIDN, kIPR
    for blk, v in zip(blocks, mv):
        w = v["hydro_w"]
        rd, t0 = 287.0, 280.0
        x1v = dict(blk.named_buffers())["coord.x1v"].double()
        z = (x1v - 6.371e6).view(1, 1, -1)
        p = 1.0e5 * torch.exp(-9.8 * z / (rd * t0))
        w[kIPR] = p.expand_as(w[kIPR])
        w[kIDN] = (p / (rd * t0)).expand_as(w[kIDN])
        tg.eos_of(blk).compute("W->U", [w, v["hydro_u"]])
    mesh.multirate_begin(mv)
    fails = 0
    nb = len(blocks)
    for a in (0, 1):
        results = []
        # one panel seeded at a time: the seeded panel's ghosts come from
        # unseeded neighbours, so its result does not depend on which
        # neighbours it has (a seed on every panel would reach the seams
        # through the exchanged momentum of the backward half)
        for p in range(nb):
            es = [tf.wave(blk, v, a, v["hydro_u"]) if tg.panel_of(blk, i) == p else torch.zeros_like(v["hydro_u"])
                  for i, (blk, v) in enumerate(zip(blocks, mv))]
            mesh.multirate_exchange(es)
            mesh.multirate_substep(es, TAU)
            i = next(i for i in range(nb) if tg.panel_of(blocks[i], i) == p)
            results.append(tg.interior(blocks[i], es[i]).double().cpu())
        ref = results[0]
        nrow = ref.shape[0]
        for p in range(1, nb):
            got = results[p]
            for r in range(nrow):
                scale = float(ref[r].abs().max())
                err = float((got[r] - ref[r]).abs().max()) / scale if scale > 0 else float((got[r] - ref[r]).abs().max())
                ok = err <= TOL
                fails += int(not ok)
                if not ok or p == 1:
                    print(f"symmetry: direction x{a + 2}, panel {p} vs panel 0, row {r}: "
                          f"max rel diff {err:.3e} {'ok' if ok else 'FAIL'}", flush=True)
    faulthandler.cancel_dump_traceback_later()
    print("PASSED" if fails == 0 else f"FAILED ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
