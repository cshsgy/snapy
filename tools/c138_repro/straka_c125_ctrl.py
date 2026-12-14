"""Xi 1797185682 (CANOE-125, due 2026-12-14): growth control for the fp32pert-vs-pert64 gap.  Two pert64 runs on the same
deck and settings as straka_c125.py (64x256, dt 0.1 s, eager, hllc, lane-2 head 99a7317e); in one the stored departures
are rounded ONCE to FP32 at t = 0 (rows rho' and E' of hydro_u, the stored representation; theta' and p' are derived from
them, the momentum rows are exactly zero at t = 0 so rounding them is a no-op) and the run then continues in FP64.
Same checkpoints and the same columns as straka_c125.py (max|dE'|, max|dp'|, max|dtheta'|, ratios to 1 x eps32 x
max|total|), plus the growth factor between checkpoints, so the pair reads next to the fp32pert rows."""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import straka_onestep as so, straka_c125 as c
from snapy import kIDN, kIPR, kIV1

NX1, NX2, DT = c.NX1, c.NX2, c.DT; CHECK_STEPS = c.CHECK_STEPS


def run(dev):
    ba, sa = so.make_block(NX1, NX2, dev, "pert64"); bb, sb = so.make_block(NX1, NX2, dev, "pert64")
    u = sb["hydro_u"]; assert u.dtype == torch.float64
    seed = {}
    for name, r in (("rho'", kIDN), ("E'", kIPR)):
        before = u[r].clone(); u[r].copy_(u[r].to(torch.float32).to(torch.float64))
        seed[name] = {"max_abs_round": (u[r] - before).abs().max().item(), "max_abs_row": before.abs().max().item()}
    mom = u[kIV1:kIV1 + 3].abs().max().item(); seed["momentum_max_abs_t0"] = mom
    assert sb["hydro_u"].dtype == torch.float64 and sa["hydro_u"].dtype == torch.float64
    print("SEED", json.dumps(seed), flush=True)
    nst = len(ba.intg.stages); assert nst == 3
    out = []; n = 0; t0 = time.time(); prev = None
    for target in CHECK_STEPS:
        if target > int(os.environ.get("CTRL_MAX_STEP", CHECK_STEPS[-1])): break
        while n < target:
            for s in range(nst): ba.forward(sa, DT, s); bb.forward(sb, DT, s)
            n += 1
        assert ba.check_redo(sa) == 0 and bb.check_redo(sb) == 0, n
        rec = c.checkpoint(ba, sa, bb, sb, n, n * DT); rec["wall_s"] = time.time() - t0
        if prev is not None:
            rec["growth_E_since_prev"] = rec["rows"]["E'"]["max_abs_diff"] / prev["rows"]["E'"]["max_abs_diff"]
            rec["growth_p_since_prev"] = rec["rows"]["p'"]["max_abs_diff"] / prev["rows"]["p'"]["max_abs_diff"]
        prev = rec
        out.append(rec); print("CHK", c.fmt(dev.type + "-ctrl", rec), flush=True); print("ROW", json.dumps({"device": dev.type, **rec}), flush=True)
    return {"seed": seed, "rows": out}


def main():
    res = {"head": os.environ.get("LANE2_HEAD", ""), "grid": f"{NX1}x{NX2}", "dt": DT, "eps32": so.EPS32,
           "pair": "pert64 (FP64 throughout) vs pert64 with rho', E' rounded once to FP32 at t = 0 then FP64",
           os.environ.get("CTRL_DEVICE", "cuda"): run(torch.device(os.environ.get("CTRL_DEVICE", "cuda")))}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("CTRL_OUT", "straka_c125_ctrl.json")), "w"), indent=1)
    print("CTRL_DONE", flush=True)


if __name__ == "__main__":
    main()
