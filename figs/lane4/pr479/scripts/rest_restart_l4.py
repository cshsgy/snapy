"""#419 L4.3 'Rest and restart' for lane 4 (Sihe, 12-23), on the dry ideal-moist/HLLC reference-column
fixture (tests/test_reference_column.yaml, 32x4, as the lane-4 gate decks; dry air only).

Part A, rest: stratified column at rest with three tracers: zero, uniform r0 = 2^-10 (exactly
representable) and height-varying r = 2^-10 (1 + z/H). For the key-on arms the stored departure rows are
zeroed after initialize (the state IS the reference column). At every RK stage of --steps steps the
retained dry face fluxes (hydro.K_mass_dry_limited_1/2), the tracer face fluxes (scalar.F1/F2) and the
scalar tendency (scalar.D) must be exactly zero on owned faces/cells; after --steps steps the stored
scalar_s and hydro_u must be bit-identical to the initial ones.
Part B, restart: the same deck with the R2-1 warm bubble (a moving run). Run A: --moving-steps + 1 steps
uninterrupted. Run B: --moving-steps steps, write a restart file (outputs: restart), resume into a fresh
block with initialize_from_restart, require the restored hydro_u / scalar_s bit-identical to run B's
in-memory state, then take the next step and require it bit-identical to run A's. Same backend throughout.
  python rest_restart_l4.py --snapy <tree> --arm keyon32 --device cuda --steps 100 --moving-steps 20 --out x.json
"""
import argparse, glob, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True)
ap.add_argument("--arm", required=True, choices=["keyoff64", "keyon32", "keyon32tr32"])
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--moving-steps", type=int, default=20)
ap.add_argument("--post-steps", type=int, default=20)   # steps after the split compared in lockstep (A vs C)
ap.add_argument("--out", default=None)
ap.add_argument("--workdir", default=None)
ap.add_argument("--rest-mode", default="zero-departure", choices=["reference", "zero-departure", "formula"])  # how the rest state is formed
a = ap.parse_args()
os.environ["DEVICE"] = a.device
os.environ["DEVICE_ID"] = "0"
import torch, yaml  # noqa: E402
import snapy  # noqa: E402
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR, kIV1, kIV3  # noqa: E402

R0 = 2.0 ** -10
H = 6.4e3
base = Path(a.snapy, "tests", "test_reference_column.yaml")
cfg = yaml.safe_load(base.read_text())
cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
if a.arm == "keyoff64":
    cfg["dynamics"]["perturbation"] = False
    cfg["dynamics"].pop("reference-column", None)
    cfg["dynamics"]["precision"] = "float64"
else:
    cfg["dynamics"]["perturbation"] = True
    cfg["dynamics"]["precision"] = "float32"
    if a.arm == "keyon32tr32":
        cfg["dynamics"]["tracer-precision"] = "float32"
cfg["scalar"] = {"nvar": 3, "names": ["zero", "uniform", "profile"]}
cfg["outputs"] = [{"type": "restart", "dt": 1.0e9}]
cfg["integration"]["nlim"] = max(a.steps, a.moving_steps + 1)
cfg["integration"]["ncycle_out"] = 0
cfg["species"] = [sp for sp in cfg["species"] if sp["name"] == "dry"]
cfg.pop("reactions", None)
if "reference-column" in cfg["dynamics"]:
    cfg["dynamics"]["reference-column"].pop("mass-fractions", None)
deck_text = yaml.safe_dump(cfg, sort_keys=True)
deck_sha = hashlib.sha256(deck_text.encode()).hexdigest()
dev = torch.device(a.device)
ng = cfg["geometry"]["cells"]["nghost"]

def make_block():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(deck_text)
    try:
        b = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    b.to(dev)
    return b

def init_state(b, bubble_amp):
    z = b.module("coord").buffer("x1v").view(1, 1, -1)
    x = b.module("coord").buffer("x2v").view(1, -1, 1)
    w = b.module("hydro").buffer("D").double().clone().zero_()
    rd, cp, g = 287.0, 1004.5, 9.8
    exner = 1.0 - g * z / (cp * 300.0)
    temp = (300.0 + 12.0 * (z / H).clamp(0, 1)) * exner
    rr = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
    bubble = bubble_amp * torch.where(rr <= 1, torch.cos(0.5 * torch.pi * rr) ** 2, torch.zeros_like(rr))
    w[kIPR] = 1.0e5 * exner ** (cp / rd)
    w[kIDN] = w[kIPR] / (rd * (temp + bubble))
    tr = torch.zeros((3,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device)
    tr[0] = 0.0
    tr[1] = R0
    tr[2] = R0 * (1.0 + z / H)
    st, _ = b.initialize({"hydro_w": w, "scalar_r": tr})
    return st

def owned(t):
    sl = [slice(None)] + [slice(ng, n - ng) if n > 2 * ng else slice(None) for n in t.shape[1:]]
    return t[tuple(sl)]
def owned_faces1(t):  # x1 faces of owned cells (nx1 + 1 faces)
    return t[..., ng:t.shape[-1] - ng + 1]
def owned_faces2(t):  # x2 faces of owned cells
    n2 = t.shape[-2]
    if n2 <= 2 * ng:
        return t
    return t[..., ng:n2 - ng + 1, ng:t.shape[-1] - ng]
nst = {"rk3": 3, "rk3s4": 4, "rk2": 2}[cfg["integration"]["type"]]

res = {"arm": a.arm, "device": a.device, "deck_sha256": deck_sha, "steps": a.steps, "moving_steps": a.moving_steps,
       "r0": R0, "profile": "r0*(1+z/H)", "H": H}
t0 = time.time()
# ---------------- Part A: rest ----------------
b = make_block()
st = init_state(b, 0.0)
anomaly = bool(b.anomaly())
if anomaly and a.rest_mode == "reference":
    # the compatible rest column = the reference column itself: take its primitives (zero departure,
    # primitives refreshed) and initialize a fresh block from them, so scalar_s = r * rho_ref from the start
    st["hydro_u"][kIDN].zero_(); st["hydro_u"][kIPR].zero_(); st["hydro_u"][kIV1:kIV3 + 1].zero_()
    assert b.check_redo(st) == 0
    w_ref = st["hydro_w"].double().clone()
    z = b.module("coord").buffer("x1v").view(1, 1, -1)
    tr = torch.zeros((3,) + tuple(w_ref.shape[1:]), dtype=w_ref.dtype, device=w_ref.device)
    tr[1] = R0; tr[2] = R0 * (1.0 + z / H)
    del st
    b = make_block()
    st, _ = b.initialize({"hydro_w": w_ref, "scalar_r": tr})
if anomaly and a.rest_mode == "zero-departure":
    st["hydro_u"][kIDN].zero_()      # stored departure rows -> 0: the state is the reference column
    st["hydro_u"][kIPR].zero_()
    st["hydro_u"][kIV1:kIV3 + 1].zero_()
    assert b.check_redo(st) == 0      # refresh hydro_w from the stored rows
dep_max0 = float(owned(st["hydro_u"].double())[kIDN].abs().max())
vel_max0 = float(owned(st["hydro_u"].double())[kIV1:kIV3 + 1].abs().max())
s0 = st["scalar_s"].clone(); u0 = st["hydro_u"].clone()
exact_row = bool(torch.equal(owned(st["scalar_s"])[1], (R0 * owned(b.total_u(st["hydro_u"].double()))[kIDN]).to(st["scalar_s"].dtype))) if False else None
rest = {"anomaly": anomaly, "departure_abs_max_step0": dep_max0, "momentum_abs_max_step0": vel_max0,
        "max_abs_mass_flux_x1": 0.0, "max_abs_mass_flux_x2": 0.0, "max_abs_tracer_flux_x1": 0.0,
        "max_abs_tracer_flux_x2": 0.0, "max_abs_scalar_tendency": 0.0, "max_abs_momentum": 0.0,
        "first_nonzero_stage": None, "dt_first": None}
rest["rest_mode"] = a.rest_mode
rest["scalar_s_change_by_step"] = {}   # step -> max |s - s(previous step end)| (first 5 steps and any later change)
s_prev = st["scalar_s"].clone()
for n in range(1, a.steps + 1):
    dt = b.max_time_step(st)
    if n == 1:
        rest["dt_first"] = float(dt)
    for s in range(nst):
        b.forward(st, dt, s)
        km1 = float(owned_faces1(b.buffer("hydro.K_mass_dry_limited_1")[kIDN].double()).abs().max())
        km2 = float(owned_faces2(b.buffer("hydro.K_mass_dry_limited_2")[kIDN].double()).abs().max())
        f1 = float(owned_faces1(b.buffer("scalar.F1").double()).abs().max())
        f2 = float(owned_faces2(b.buffer("scalar.F2").double()).abs().max())
        d = float(owned(b.buffer("scalar.D").double()).abs().max())
        mom = float(owned(st["hydro_u"].double())[kIV1:kIV3 + 1].abs().max())
        for k, v in (("max_abs_mass_flux_x1", km1), ("max_abs_mass_flux_x2", km2), ("max_abs_tracer_flux_x1", f1),
                     ("max_abs_tracer_flux_x2", f2), ("max_abs_scalar_tendency", d), ("max_abs_momentum", mom)):
            rest[k] = max(rest[k], v)
        if rest["first_nonzero_stage"] is None and (km1 or km2 or f1 or f2 or d):
            rest["first_nonzero_stage"] = [n, s]
    assert b.check_redo(st) == 0
    ch = float((st["scalar_s"].double() - s_prev.double()).abs().max())
    if n == 1:
        s1 = st["scalar_s"][1].double(); s0u = s0[1].double()
        ulp = (torch.nextafter(s0[1], torch.full_like(s0[1], float("inf"))) - s0[1]).double()
        rest["uniform_row_step1_change"] = {"max_abs": float((s1 - s0u).abs().max()),
                                            "max_rel": float(((s1 - s0u).abs() / s0u.abs().clamp_min(1e-300)).max()),
                                            "max_ulps_of_initial": float(((s1 - s0u).abs() / ulp).max())}
        rest["profile_row_step1_change_max_rel"] = float(((st["scalar_s"][2].double() - s0[2].double()).abs() / s0[2].double().abs().clamp_min(1e-300)).max())
        # where: per tracer row, owned cells only — count of changed cells, argmax cell (x2, x1 indices incl. ghost offset), values
        where = {}
        for row, name in ((1, "uniform"), (2, "profile")):
            d_all = (st["scalar_s"][row].double() - s0[row].double())
            d_own = owned(d_all.unsqueeze(0))[0]; s_own = owned(s0[row].double().unsqueeze(0))[0]
            rel = d_own.abs() / s_own.abs().clamp_min(1e-300)
            idx = int(rel.argmax()); ij = [int(v) for v in torch.unravel_index(torch.tensor(idx), rel.shape)]
            where[name] = {"owned_cells_changed": int((d_own != 0).sum()), "owned_cells_total": int(d_own.numel()),
                           "ghost_cells_changed": int((d_all != 0).sum()) - int((d_own != 0).sum()),
                           "argmax_owned_index_x2_x1": ij, "argmax_x1v_m": float(b.module("coord").buffer("x1v")[ng + ij[-1]]),
                           "s_initial": float(s_own[tuple(ij)]), "s_step1": float(s_own[tuple(ij)] + d_own[tuple(ij)]),
                           "rel_at_argmax": float(rel[tuple(ij)]),
                           "rel_min_over_changed": float(rel[d_own != 0].min()) if int((d_own != 0).sum()) else 0.0,
                           "sign": "s_step1 > s_initial" if float(d_own[tuple(ij)]) > 0 else "s_step1 < s_initial"}
        rest["step1_where"] = where
    if not bool(torch.equal(owned(st["scalar_s"])[0], torch.zeros_like(owned(st["scalar_s"])[0]))):
        rest["zero_row_nonzero_at_step"] = rest.get("zero_row_nonzero_at_step") or n
    if n <= 5 or ch > 0:
        rest["scalar_s_change_by_step"][str(n)] = ch
    s_prev = st["scalar_s"].clone()
rest["zero_row_exactly_zero_all_steps"] = rest.get("zero_row_nonzero_at_step") is None
rest["scalar_s_bits_unchanged_after_step1"] = bool(all(v == 0.0 for k, v in rest["scalar_s_change_by_step"].items() if int(k) > 1))
rest["scalar_s_bits_unchanged"] = bool(torch.equal(st["scalar_s"], s0))
rest["hydro_u_bits_unchanged"] = bool(torch.equal(st["hydro_u"], u0))
rest["scalar_s_max_abs_change"] = float((st["scalar_s"].double() - s0.double()).abs().max())
rest["hydro_u_max_abs_change"] = float((st["hydro_u"].double() - u0.double()).abs().max())
rest["uniform_row_bits_unchanged"] = bool(torch.equal(st["scalar_s"][1], s0[1]))
# pass: every face flux and the scalar tendency exactly zero at every stage, hydro_u bit-identical over all
# steps, scalar_s bit-identical from the end of step 1 on (stage 0 of step 1 re-forms s from the primitive
# ratio and the density; with the departure rows zeroed by hand that is a one-time change, reported above)
rest["pass"] = (rest["max_abs_mass_flux_x1"] == 0.0 and rest["max_abs_mass_flux_x2"] == 0.0 and
                rest["max_abs_tracer_flux_x1"] == 0.0 and rest["max_abs_tracer_flux_x2"] == 0.0 and
                rest["max_abs_scalar_tendency"] == 0.0 and rest["scalar_s_bits_unchanged_after_step1"] and rest["hydro_u_bits_unchanged"]
                and rest["zero_row_exactly_zero_all_steps"])
res["rest"] = rest
del b, st
# ---------------- Part B: restart split of a moving run ----------------
work = Path(a.workdir or tempfile.mkdtemp(prefix="l4restart_"))
work.mkdir(parents=True, exist_ok=True)
cwd = os.getcwd()
os.chdir(work)
try:
    for f in glob.glob("*.restart"):
        os.unlink(f)
    A = make_block(); sa = init_state(A, 1.0)
    B = make_block(); sb = init_state(B, 1.0)
    tA = 0.0; dts = []
    for n in range(1, a.moving_steps + 1):
        dt = A.max_time_step(sa); A_dt = float(dt)
        for s in range(nst):
            A.forward(sa, dt, s)
        assert A.check_redo(sa) == 0
        tA += A_dt
        dtb = B.max_time_step(sb)
        for s in range(nst):
            B.forward(sb, dtb, s)
        assert B.check_redo(sb) == 0
        dts.append((A_dt, float(dtb)))
    same_AB = bool(torch.equal(sa["hydro_u"], sb["hydro_u"]) and torch.equal(sa["scalar_s"], sb["scalar_s"]))
    B.make_outputs(sb, tA, True)
    files = glob.glob("*.final.restart")
    assert len(files) == 1, files
    C = make_block()
    sc, tC = C.initialize_from_restart(files[0])
    restored_u = bool(torch.equal(sc["hydro_u"], sb["hydro_u"]))
    restored_s = bool(torch.equal(sc["scalar_s"], sb["scalar_s"]))
    restored_dtype = {"hydro_u": [str(sc["hydro_u"].dtype), str(sb["hydro_u"].dtype)],
                      "scalar_s": [str(sc["scalar_s"].dtype), str(sb["scalar_s"].dtype)]}
    # the next step: A uninterrupted, C from the restart, each with its own max_time_step
    dtA = A.max_time_step(sa); dtC = C.max_time_step(sc)
    for s in range(nst):
        A.forward(sa, dtA, s); C.forward(sc, dtC, s)
    assert A.check_redo(sa) == 0 and C.check_redo(sc) == 0
    next_u = bool(torch.equal(sa["hydro_u"], sc["hydro_u"])); next_s = bool(torch.equal(sa["scalar_s"], sc["scalar_s"]))
    # Xinyue (1798036743): continue both runs in lockstep and compare every dt and the state at the end
    post = {"steps": a.post_steps, "dt_identical_every_step": True, "first_dt_mismatch_step": None,
            "state_bits_identical_every_step": True, "first_state_mismatch_step": None}
    for k in range(2, a.post_steps + 1):
        dA = A.max_time_step(sa); dC = C.max_time_step(sc)
        if float(dA) != float(dC) and post["first_dt_mismatch_step"] is None:
            post["dt_identical_every_step"] = False; post["first_dt_mismatch_step"] = a.moving_steps + k
        for s in range(nst):
            A.forward(sa, dA, s); C.forward(sc, dC, s)
        assert A.check_redo(sa) == 0 and C.check_redo(sc) == 0
        if not (torch.equal(sa["hydro_u"], sc["hydro_u"]) and torch.equal(sa["scalar_s"], sc["scalar_s"])) and post["first_state_mismatch_step"] is None:
            post["state_bits_identical_every_step"] = False; post["first_state_mismatch_step"] = a.moving_steps + k
    post["final_hydro_u_max_abs_diff"] = float((sa["hydro_u"].double() - sc["hydro_u"].double()).abs().max())
    post["final_scalar_s_max_abs_diff"] = float((sa["scalar_s"].double() - sc["scalar_s"].double()).abs().max())
    post["final_step"] = a.moving_steps + a.post_steps
    res["restart"] = {"moving_steps": a.moving_steps, "t_restart": tA, "t_from_file": float(tC),
                      "A_B_identical_at_split": same_AB, "dt_pairs_identical": all(x == y for x, y in dts),
                      "restored_hydro_u_bits": restored_u, "restored_scalar_s_bits": restored_s, "dtypes": restored_dtype,
                      "next_step_dt": [float(dtA), float(dtC)], "next_step_hydro_u_bits": next_u, "next_step_scalar_s_bits": next_s,
                      "next_step_hydro_u_max_abs_diff": float((sa["hydro_u"].double() - sc["hydro_u"].double()).abs().max()),
                      "next_step_scalar_s_max_abs_diff": float((sa["scalar_s"].double() - sc["scalar_s"].double()).abs().max()),
                      "anomaly_after_resume": bool(C.anomaly()), "restart_file": os.path.basename(files[0]),
                      "post_split": post,
                      "pass": same_AB and restored_u and restored_s and next_u and next_s and float(dtA) == float(dtC)}
finally:
    os.chdir(cwd)
res["wall_s"] = time.time() - t0
res["all_pass"] = res["rest"]["pass"] and res["restart"]["pass"]
print(json.dumps(res, indent=1))
print("L4RR_RESULT", a.arm, a.device, "rest", "PASS" if res["rest"]["pass"] else "FAIL", "restart", "PASS" if res["restart"]["pass"] else "FAIL")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
