"""CANOE-117 (b): after ONE full RK step on the lane-2 Straka deck (one-species ideal-moist dry gas, reference column,
hllc; straka_bench.ARMS), the FP32 stored departures (fp32pert) vs the FP64 key-on departures (pert64), rows rho', E'
(stored) and theta', p' (totals rebuilt in FP64 from the stored departures and the FP64 reference), each measured as
max|FP32 - FP64| divided by eps32 x max|FP64 departure| of that row over the deck, the convention of
test_fp32_init_departures. Ruled threshold: 8 (t = 0 threshold: 1). Eager execution so CPU and CUDA run the same path;
dt = 0.1 s x 64 / nx1 as in the gate rows. Also reports the absolute one-step max|dp'| per grid: the 128x512 CUDA value
sizes the per-step p' noise of the control (straka_noise.py, NOISE_PA)."""
import json, os, sys, tempfile, yaml, torch
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import straka_bench as sb
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR, kIV1

EPS32 = float(torch.finfo(torch.float32).eps); GAMMA = 1.4; NG = 3
GRIDS = [tuple(int(v) for v in g.split("x")) for g in os.environ.get("ONESTEP_GRIDS", "32x128,64x256,128x512").split(",")]


def make_block(nx1, nx2, device, arm):
    root = Path(os.environ["SNAPY_EXAMPLES"]); cfg = yaml.safe_load((root / "straka.yaml").read_text())
    cfg["geometry"]["cells"].update(nx1=nx1, nx2=nx2); cfg["distribute"]["nb2"] = 1; cfg["outputs"] = []
    dyn, want = sb.ARMS[arm]; sb.moist_dry_deck(cfg); cfg["dynamics"].update(dyn)
    cfg["integration"].update({"ncycle_out": 0, "execution": "eager", "execution-strict": False, "nlim": -1, "tlim": 1.0e9})
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(cfg, f)
    try: block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally: os.unlink(f.name)
    block.to(device)
    z = block.module("coord").buffer("x1v").view(1, 1, -1); x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    temp = 300.0 - 9.8 * z / sb.CP
    w[kIPR] = 1.0e5 * (temp / 300.0) ** (sb.CP / sb.RD)
    radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
    temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (sb.RD * temp)
    ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)
    state, _ = block.initialize({"hydro_w": w, "scalar_r": ratio})
    assert state["hydro_u"].dtype == want, (arm, state["hydro_u"].dtype)
    return block, state


def departures(block, state):
    u = state["hydro_u"].double()
    ref = dict(block.module("hydro").named_buffers())["ref.u0"].double()
    r = ref.expand(2, *u.shape[1:])
    rho = u[kIDN] + r[0]; energy = u[kIPR] + r[1]
    m = u[kIV1:kIV1 + 3]; ke = 0.5 * (m * m).sum(0) / rho
    p = (GAMMA - 1.0) * (energy - ke)
    theta = p / (rho * sb.RD) * (1.0e5 / p) ** (sb.RD / sb.CP)
    sl = (slice(None), slice(NG, -NG), slice(NG, -NG))
    return {"rho'": u[kIDN][sl], "E'": u[kIPR][sl], "theta'": (theta - 300.0)[sl], "p'": (p - (GAMMA - 1.0) * r[1])[sl]}


def compare(d64, d32):
    rows = {}
    for name in ("rho'", "E'", "theta'", "p'"):
        scale = d64[name].abs().max().item(); bound = EPS32 * scale
        diff = (d32[name].cpu() - d64[name].cpu()).abs().max().item()
        rows[name] = {"max_abs_departure64": scale, "max_abs_diff": diff, "bound_1ulp32": bound, "ratio": diff / bound if bound > 0 else float("inf")}
    return rows


def main():
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    table = []
    for dev in devices:
        for nx1, nx2 in GRIDS:
            dt = 0.1 * 64.0 / nx1
            arms = {}
            for arm in ("pert64", "fp32pert"):
                block, state = make_block(nx1, nx2, dev, arm)
                d0 = departures(block, state)
                nst = len(block.intg.stages)
                for s in range(nst): block.forward(state, dt, s)
                assert block.check_redo(state) == 0, (arm, nx1, nx2)
                arms[arm] = {"t0": d0, "t1": departures(block, state), "stages": nst}
            rec = {"device": dev.type, "grid": f"{nx1}x{nx2}", "dt": dt, "stages": arms["pert64"]["stages"],
                   "t0": compare(arms["pert64"]["t0"], arms["fp32pert"]["t0"]),
                   "step1": compare(arms["pert64"]["t1"], arms["fp32pert"]["t1"])}
            rec["t0_pass_1"] = all(r["ratio"] <= 1.0 for r in rec["t0"].values())
            rec["step1_pass_8"] = all(r["ratio"] <= 8.0 for r in rec["step1"].values())
            print("ROW", json.dumps(rec), flush=True)
            s1 = rec["step1"]; dp1 = s1["p'"]["max_abs_diff"]; dth1 = s1["theta'"]["max_abs_diff"]
            t0s = " ".join(f"{k}:{v['ratio']:.2f}" for k, v in rec["t0"].items())
            s1s = " ".join(f"{k}:{v['ratio']:.2f}" for k, v in s1.items())
            print(f"{dev.type} {nx1}x{nx2} dt={dt:g} stages={rec['stages']} | t=0 ratios {t0s} | one step ratios {s1s}"
                  f" | one-step max|dp'| {dp1:.3e} Pa max|dtheta'| {dth1:.3e} K"
                  f" | t0 {'PASS' if rec['t0_pass_1'] else 'FAIL'}(<=1) step1 {'PASS' if rec['step1_pass_8'] else 'FAIL'}(<=8)", flush=True)
            table.append(rec)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "straka_onestep.json")
    json.dump(table, open(out, "w"), indent=1)
    ctrl = [r for r in table if r["device"] == "cuda" and r["grid"] == "128x512"]
    if ctrl: print("NOISE_PA_128x512_cuda %.6e" % ctrl[0]["step1"]["p'"]["max_abs_diff"], flush=True)
    print("ONESTEP_DONE", flush=True)


if __name__ == "__main__":
    main()
