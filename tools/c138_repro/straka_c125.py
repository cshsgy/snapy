"""CANOE-125 ruling nhz-20261213-1305-1, item 1 (Xi 1797185258, due 2026-12-14): on the lane-2 Straka deck at 99a7317e
(straka_onestep.make_block: one-species ideal-moist dry gas, reference column, hllc, eager), 64x256, dt 0.1 s, the FP32
stored-departure arm (fp32pert) vs the FP64 perturbation-form arm (pert64) on the same deck and head.  Rows E' and p':
max|FP32 - FP64| after the first full RK3 step and after 300 s, checked against the new bound 1 x eps32 x max|total| of
the row at that time (E_total = E' + E_ref, p_total from the FP64 totals, interior cells).  rho' and theta' keep the
CANOE-117 bound 8 x eps32 x max|FP64 departure| after one step (reported for completeness).  Intermediate checkpoints
(1 s, 10 s, 100 s) show whether max|dE'| and max|dp'| grow.  The CANOE-117 ratio (eps32 x max|departure|) is kept beside
the new one for continuity.  CPU runs the first step only (cross-check); CUDA runs the whole 300 s."""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import straka_onestep as so
from snapy import kIDN, kIPR, kIV1

EPS32 = so.EPS32; GAMMA = so.GAMMA; NG = so.NG
NX1, NX2 = 64, 256; DT = 0.1
CHECK_STEPS = [1, 10, 100, 1000, 3000]   # 0.1 s, 1 s, 10 s, 100 s, 300 s
SL = (slice(None), slice(NG, -NG), slice(NG, -NG))


def totals(block, state):
    u = state["hydro_u"].double()
    ref = dict(block.module("hydro").named_buffers())["ref.u0"].double().expand(2, *u.shape[1:])
    rho = u[kIDN] + ref[0]; energy = u[kIPR] + ref[1]
    m = u[kIV1:kIV1 + 3]; ke = 0.5 * (m * m).sum(0) / rho
    p = (GAMMA - 1.0) * (energy - ke)
    return {"E": energy[SL], "p": p[SL], "rho": rho[SL]}


def checkpoint(b64, s64, b32, s32, step, t):
    d64, d32 = so.departures(b64, s64), so.departures(b32, s32)
    tot = totals(b64, s64)
    rec = {"step": step, "t": t, "rows": {}}
    for name, tot_name in (("E'", "E"), ("p'", "p"), ("rho'", "rho"), ("theta'", None)):
        diff = (d32[name].cpu() - d64[name].cpu()).abs().max().item()
        dep = d64[name].abs().max().item()
        row = {"max_abs_diff": diff, "max_abs_departure64": dep,
               "bound_c117_8x": 8.0 * EPS32 * dep, "ratio_c117": diff / (EPS32 * dep) if dep > 0 else float("inf")}
        if tot_name is not None:
            tmax = tot[tot_name].abs().max().item()
            row.update({"max_abs_total64": tmax, "bound_c125_1x_eps32_total": EPS32 * tmax,
                        "ratio_c125": diff / (EPS32 * tmax) if tmax > 0 else float("inf")})
        rec["rows"][name] = row
    e, p = rec["rows"]["E'"], rec["rows"]["p'"]
    rec["E_p_pass_c125"] = e["ratio_c125"] <= 1.0 and p["ratio_c125"] <= 1.0
    rec["rho_theta_pass_c117_8"] = rec["rows"]["rho'"]["ratio_c117"] <= 8.0 and rec["rows"]["theta'"]["ratio_c117"] <= 8.0
    return rec


def fmt(dev, rec):
    e, p, r, th = (rec["rows"][k] for k in ("E'", "p'", "rho'", "theta'"))
    return (f"{dev} step {rec['step']} t={rec['t']:.1f}s | max|dE'| {e['max_abs_diff']:.4e} J/m3 = {e['ratio_c125']:.4f} x eps32 x max|E_tot| "
            f"({e['max_abs_total64']:.4e}; bound {e['bound_c125_1x_eps32_total']:.4e}) | max|dp'| {p['max_abs_diff']:.4e} Pa = "
            f"{p['ratio_c125']:.4f} x eps32 x max|p_tot| ({p['max_abs_total64']:.4e}; bound {p['bound_c125_1x_eps32_total']:.4e}) | "
            f"c117 ratios E' {e['ratio_c117']:.2f} p' {p['ratio_c117']:.2f} rho' {r['ratio_c117']:.2f} theta' {th['ratio_c117']:.2f} | "
            f"max|dtheta'| {th['max_abs_diff']:.3e} K | E'/p' c125 {'PASS' if rec['E_p_pass_c125'] else 'FAIL'}")


def run(dev, max_step):
    b64, s64 = so.make_block(NX1, NX2, dev, "pert64"); b32, s32 = so.make_block(NX1, NX2, dev, "fp32pert")
    nst = len(b64.intg.stages); assert nst == len(b32.intg.stages) == 3, nst
    out = []; n = 0; t0 = time.time()
    for target in CHECK_STEPS:
        if target > max_step: break
        while n < target:
            for s in range(nst): b64.forward(s64, DT, s); b32.forward(s32, DT, s)
            n += 1
        assert b64.check_redo(s64) == 0 and b32.check_redo(s32) == 0, n
        rec = checkpoint(b64, s64, b32, s32, n, n * DT); rec["wall_s"] = time.time() - t0
        out.append(rec); print("CHK", fmt(dev.type, rec), flush=True); print("ROW", json.dumps({"device": dev.type, **rec}), flush=True)
    return out


def main():
    res = {"head": os.environ.get("LANE2_HEAD", ""), "grid": f"{NX1}x{NX2}", "dt": DT, "eps32": EPS32,
           "convention": "dX' = fp32pert arm minus pert64 arm (same deck, same head, same step count); 'first step' = one full RK3 step (3 stages); "
                         "max|total| = max over interior cells of the FP64 total (E' + E_ref; p from the FP64 totals) at the same time",
           "cpu": run(torch.device("cpu"), int(os.environ.get("C125_CPU_STEPS", "1"))) if os.environ.get("C125_CPU", "1") == "1" else None,
           "cuda": run(torch.device("cuda"), CHECK_STEPS[-1]) if torch.cuda.is_available() and os.environ.get("C125_CUDA", "1") == "1" else None}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("C125_OUT", "straka_c125.json")), "w"), indent=1)
    print("C125_DONE", flush=True)


if __name__ == "__main__":
    main()
