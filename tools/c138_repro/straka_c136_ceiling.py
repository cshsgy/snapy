"""CANOE-136 ceiling: the best any arithmetic change (option (b)/(c)) can reach under FP32 STORAGE.  Arm A = pert64 (FP64
throughout); arm B = pert64 arithmetic with every hydro_u row rounded to FP32 after EVERY RK stage (what the FP32 arm
stores between stages).  Same deck, grid, dt, checkpoints and columns as straka_c125.py / straka_c125_ctrl.py, so the
row reads next to the fp32pert and the t = 0 control columns."""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import straka_onestep as so, straka_c125 as c

NX1, NX2, DT = c.NX1, c.NX2, c.DT; CHECK_STEPS = c.CHECK_STEPS


def run(dev):
    ba, sa = so.make_block(NX1, NX2, dev, "pert64"); bb, sb = so.make_block(NX1, NX2, dev, "pert64")
    assert sa["hydro_u"].dtype == torch.float64 and sb["hydro_u"].dtype == torch.float64
    u = sb["hydro_u"]; u.copy_(u.to(torch.float32).to(torch.float64))  # the t = 0 store, as the FP32 arm
    nst = len(ba.intg.stages); assert nst == 3
    out = []; n = 0; t0 = time.time(); prev = None
    for target in CHECK_STEPS:
        if target > int(os.environ.get("CEILING_MAX_STEP", CHECK_STEPS[-1])): break
        while n < target:
            for s in range(nst):
                ba.forward(sa, DT, s); bb.forward(sb, DT, s)
                u = sb["hydro_u"]; u.copy_(u.to(torch.float32).to(torch.float64))
            n += 1
        assert ba.check_redo(sa) == 0 and bb.check_redo(sb) == 0, n
        rec = c.checkpoint(ba, sa, bb, sb, n, n * DT); rec["wall_s"] = time.time() - t0
        if prev is not None:
            rec["growth_E_since_prev"] = rec["rows"]["E'"]["max_abs_diff"] / prev["rows"]["E'"]["max_abs_diff"]
        prev = rec
        out.append(rec); print("CHK", c.fmt(dev.type + "-ceiling", rec), flush=True); print("ROW", json.dumps({"device": dev.type, **rec}), flush=True)
    return {"rows": out}


def main():
    res = {"head": os.environ.get("LANE2_HEAD", ""), "grid": f"{NX1}x{NX2}", "dt": DT, "eps32": so.EPS32,
           "pair": "pert64 (FP64 throughout) vs pert64 arithmetic with hydro_u rounded to FP32 after every RK stage (storage-only arm)",
           os.environ.get("CEILING_DEVICE", "cuda"): run(torch.device(os.environ.get("CEILING_DEVICE", "cuda")))}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("CEILING_OUT", "straka_c136_ceiling.json")), "w"), indent=1)
    print("CEILING_DONE", flush=True)


if __name__ == "__main__":
    main()
