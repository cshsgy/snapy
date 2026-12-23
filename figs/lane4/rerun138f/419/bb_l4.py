"""#419 L4.3 block-boundary / flux-reversal checks for lane 4 (Sihe, 12-23), on top of the rule driver
gates_l4_rule.py (Jiachen, 728e28a8) semantics, extended to a two-block snapy.Mesh.

Deck: the dry rule-pass deck (tests/test_reference_column.yaml, ideal-moist/HLLC, dry air only), widened to
32x8 cells (x2 0..3.2 km, dx2 400 m, periodic), no warm bubble, uniform horizontal wind u2 = --wind m/s.
distribute nb2 = --nb2 (2: block boundary at x2 = 1.6 km; 1: one block, control).  Tracers: uniform r0 and a
cos^2 pulse (radius 600 m, centre z = 1.5 km, x2 centre = 1.6 km -/+ 0.6 km on the upwind side of the face),
peak exactly at the bound b.
Scored: step-1 first-stage face fluxes at the block face (sign, donor bound, uniform ratio, donor-cell ratio),
step-1 block inventory exchange of the pulse, gates 1-3 + the settled gate-2 rule at N=1 and N=--steps over
all owned cells of all blocks, and the final owned state (for the 1-block vs 2-block comparison).
  python bb_l4.py --snapy <tree> --arm keyon32 --device cuda --nb2 2 --wind 10 --steps 100 --out x.json
"""
import argparse, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True)
ap.add_argument("--arm", required=True, choices=["keyoff64", "keyon32", "keyon32tr32"])
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--bound", type=float, default=2.0e-3)
ap.add_argument("--r0", type=float, default=1.0e-3)
ap.add_argument("--wind", type=float, default=10.0)
ap.add_argument("--nb2", type=int, default=2, choices=[1, 2])
ap.add_argument("--deckdir", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--state-out", default=None)
a = ap.parse_args()
os.environ["DEVICE"] = a.device
os.environ["DEVICE_ID"] = "0"
import torch, yaml  # noqa: E402
import snapy  # noqa: E402
from snapy import kIDN, kIPR, kIV2  # noqa: E402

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
cfg["scalar"] = {"nvar": 2, "names": ["uniform", "pulse"], "upper-bound": a.bound}
cfg["outputs"] = []
cfg["integration"]["nlim"] = a.steps
# dry air only (rule driver --dry)
cfg["species"] = [sp for sp in cfg["species"] if sp["name"] == "dry"]
cfg.pop("reactions", None)
if "reference-column" in cfg["dynamics"]:
    cfg["dynamics"]["reference-column"].pop("mass-fractions", None)
# 419: 32x8 cells, two blocks in x2
cfg["geometry"]["cells"].update(nx1=32, nx2=8, nx3=1)
cfg["geometry"]["bounds"].update(x2min=0.0, x2max=3.2e3)
cfg["distribute"].update(nb2=a.nb2, nb3=1, blocks_per_process=a.nb2)
deck_text = yaml.safe_dump(cfg, sort_keys=True)
deck_sha = hashlib.sha256(deck_text.encode()).hexdigest()
if a.deckdir:
    Path(a.deckdir).mkdir(parents=True, exist_ok=True)
    Path(a.deckdir, f"{a.arm}_nb{a.nb2}.yaml").write_text(deck_text)
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
    f.write(deck_text)
try:
    opts = snapy.MeshOptions.from_yaml(f.name)
    opts.blocks_per_process(a.nb2)
    mesh = snapy.Mesh(opts)
finally:
    os.unlink(f.name)
dev = torch.device(a.device)
blocks = list(mesh.blocks)
for b in blocks:  # as the JW06 Mesh driver: move every block (and its halo buffers) to the device first
    b.to(dev)
assert len(blocks) == a.nb2, len(blocks)
ng = cfg["geometry"]["cells"]["nghost"]
XB = 1.6e3                                   # the block face (nb2 = 2) / the same x2 for nb2 = 1
xc = XB - 600.0 if a.wind > 0 else XB + 600.0  # pulse centre: upwind side, touching the face

# --- initial state per block: stratified dry air at rest + uniform wind, two tracers ---
rd, cp, g = 287.0, 1004.5, 9.8
inits = []
for b in blocks:
    z = b.module("coord").buffer("x1v").view(1, 1, -1)
    x = b.module("coord").buffer("x2v").view(1, -1, 1)
    w = b.module("hydro").buffer("D").double().clone().zero_()
    exner = 1.0 - g * z / (cp * 300.0)
    temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
    w[kIPR] = 1.0e5 * exner ** (cp / rd)
    w[kIDN] = w[kIPR] / (rd * temp)
    w[kIV2] = a.wind
    rr = (((x - xc) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
    pulse = torch.where(rr <= 1, torch.cos(0.5 * torch.pi * rr) ** 2, torch.zeros_like(rr))
    tr = torch.zeros((2,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device)
    tr[0] = a.r0
    tr[1] = a.bound * pulse
    inits.append({"hydro_w": w, "scalar_r": tr})
states, _ = mesh.initialize(inits)
# initial stored tracer density and FP64 total dry density per block (ghosts included), for the donor check
init_s = [st["scalar_s"].double().clone() for st in states]
init_rho = [blocks[i].total_u(states[i]["hydro_u"].double())[kIDN].clone() for i in range(len(blocks))]

def owned(t):
    sl = [slice(None)] + [slice(ng, n - ng) if n > 2 * ng else slice(None) for n in t.shape[1:]]
    return t[tuple(sl)]
vols = []
for b in blocks:
    vol = b.module("coord").cell_volume().double()
    vols.append(owned(vol.unsqueeze(0))[0] if vol.dim() == 3 else vol)
def rho_d(i):  # FP64 total dry density of block i from the stored departure + FP64 reference
    return owned(blocks[i].total_u(states[i]["hydro_u"].double()))[kIDN]
def cat2(ts):  # owned fields of all blocks along x2 in physical order (blocks are ordered by x2)
    return torch.cat(ts, dim=-2)
def s_all():
    return cat2([owned(st["scalar_s"].double()) for st in states])
def rho_all():
    return cat2([rho_d(i) for i in range(len(blocks))])
vol_all = cat2(vols)
def inventory(s=None):
    s = s_all() if s is None else s
    return [float((s[j] * vol_all).sum()) for j in range(2)]
def block_inventory(j):
    return [float((owned(states[i]["scalar_s"].double())[j] * vols[i]).sum()) for i in range(len(blocks))]

tdt = states[0]["scalar_s"].dtype
u_p = 2.0 ** -24 if tdt == torch.float32 else 2.0 ** -53
k_p = 8 if tdt == torch.float32 else 2
u64, u32 = 2.0 ** -53, 2.0 ** -24
def ulp_p(B):
    Bp = B.to(tdt)
    return (torch.nextafter(Bp, torch.full_like(Bp, float("inf"))) - Bp).double()

I0 = inventory()
r_cell0 = s_all()[0] / rho_all()
r0_ref = float(r_cell0.mean())
n0_offset_vs_input = float((r_cell0 / a.r0 - 1.0).abs().max())
n0_offset_vs_mean = float((r_cell0 / r0_ref - 1.0).abs().max())
def dep_frac():
    if not blocks[0].anomaly():
        return 0.0
    return max(float((owned(states[i]["hydro_u"].double())[kIDN].abs() / rho_d(i)).max()) for i in range(len(blocks)))
D_hist = [dep_frac()]
nst = {"rk3": 3, "rk3s4": 4, "rk2": 2}[cfg["integration"]["type"]]  # the deck's integrator (rk3)
# the block face: with nb2 = 2 it is block 0's x2 face index ng + nx2_local (right face of its last owned
# cell) and block 1's face index ng; with nb2 = 1 it is face index ng + 4 of the single block
x2f = [b.module("coord").buffer("x2f") for b in blocks]
if a.nb2 == 2:
    face = [(0, ng + 4), (1, ng)]
else:
    face = [(0, ng + 4)]
for i, j in face:
    assert abs(float(x2f[i][j]) - XB) < 1e-6, (i, j, float(x2f[i][j]))
dx2 = float(x2f[0][ng + 1] - x2f[0][ng])
pulse_I0_blocks = block_inventory(1)

worst_excess_ulp, min_s, bound_viol, neg_cells = -math.inf, math.inf, 0, 0
report, first, t0 = {}, {}, time.time()
t_phys = 0.0                                                   # elapsed model time (sum of accepted dt)
r_max_over_b_step0 = float((s_all()[1] / rho_all()).max() / a.bound)  # pulse peak at step 0, in units of b
for n in range(1, a.steps + 1):
    dt = mesh.max_time_step(states)
    t_phys += float(dt)
    for st in range(nst):
        mesh.forward(states, dt, st)
        if n == 1 and st == 0:
            # first transfer at the block face: tracer face flux vs the retained dry flux, per x1 row
            fr = {}
            for i, j in face:
                F2 = blocks[i].buffer("scalar.F2").double()[:, 0, j, ng:-ng]            # (2, nx1)
                Fm = blocks[i].buffer("hydro.K_mass_dry_limited_2").double()[kIDN, 0, j, ng:-ng]
                fr[i] = (F2, Fm)
            F2, Fm = fr[face[0][0]]
            if len(face) == 2:
                F2b, Fmb = fr[face[1][0]]
                face_agree = {"scalar_F2_max_abs_diff": float((F2 - F2b).abs().max()),
                              "mass_max_abs_diff": float((Fm - Fmb).abs().max())}
                # the periodic face x2 = 0 == 3.2 km: block 0's face ng, block 1's face ng + 4
                P0 = blocks[0].buffer("scalar.F2").double()[:, 0, ng, ng:-ng]
                P1 = blocks[1].buffer("scalar.F2").double()[:, 0, ng + 4, ng:-ng]
                M0 = blocks[0].buffer("hydro.K_mass_dry_limited_2").double()[kIDN, 0, ng, ng:-ng]
                M1 = blocks[1].buffer("hydro.K_mass_dry_limited_2").double()[kIDN, 0, ng + 4, ng:-ng]
                periodic_face = {"x2f_block0": float(x2f[0][ng]), "x2f_block1": float(x2f[1][ng + 4]),
                                 "pulse_flux_max_abs": float(P0[1].abs().max()),
                                 "uniform_flux_max_abs": float(P0[0].abs().max()),
                                 "mass_flux_max_abs": float(M0.abs().max()),
                                 "both_blocks_agree": {"scalar_F2_max_abs_diff": float((P0 - P1).abs().max()),
                                                       "mass_max_abs_diff": float((M0 - M1).abs().max())}}
            else:
                face_agree = None
                periodic_face = None
            # donor cell = upwind cell adjacent to the face (pre-stage values, i.e. the initial state)
            if a.wind > 0:
                di, dj = (0, ng + 3) if a.nb2 == 2 else (0, ng + 3)
            else:
                di, dj = (1, ng) if a.nb2 == 2 else (0, ng + 4)
            s_init = init_s[di][:, 0, dj, ng:-ng]       # (2, nx1): initial stored tracer density of the donor column
            rho_init = init_rho[di][0, dj, ng:-ng]       # (nx1)
            nz = F2[1].abs() > 0
            mass_sign_ok = bool(((F2[1] * Fm)[nz] >= 0).all()) if nz.any() else True
            transfer = (F2[1].abs() * dt)                 # pulse mass per face area crossing in one full-dt stage
            donor_cap = s_init[1] * dx2                   # pulse mass per face area held by the donor cell
            cap_ratio = float((transfer[nz] / donor_cap[nz]).max()) if nz.any() else 0.0
            mnz = Fm.abs() > 0
            uni_ratio_err = float(((F2[0][mnz] / Fm[mnz]) / a.r0 - 1.0).abs().max()) if mnz.any() else 0.0
            # the face ratio r = face_u / face_rho is formed in the flux dtype (scalar.cpp: face_u =
            # policy.cast(kFlux, u) under the key), so the uniform-ratio limit uses u_32 when the key is on
            u_face = u32 if cfg["dynamics"]["perturbation"] else u64
            k_face = 8 if cfg["dynamics"]["perturbation"] else 2
            r_don = s_init[1] / rho_init
            dc = (Fm * r_don)
            dcnz = dc.abs() > 0
            donor_cell_ratio = (F2[1][dcnz] / dc[dcnz])
            # Jiachen (1798027394): require a nonzero pulse flux on the rows where the donor cell holds a
            # clear part of the pulse (donor ratio >= 0.1 b); a scheme reading the wrong side would give 0
            clear = r_don >= 0.1 * a.bound
            nonzero_on_clear = bool((F2[1][clear].abs() > 0).all()) if clear.any() else False
            rows = {"x1v_km": [float(v) / 1e3 for v in blocks[0].module("coord").buffer("x1v")[ng:-ng]],
                    "mass_flux": Fm.tolist(), "pulse_flux": F2[1].tolist(), "uniform_flux": F2[0].tolist(),
                    "donor_r_pulse": r_don.tolist(), "donor_s_pulse": s_init[1].tolist(),
                    "pulse_flux_over_donor_cell_flux": [float(F2[1][i] / dc[i]) if float(dc[i]) != 0 else None for i in range(len(dc))]}
            first = {"dt": float(dt), "rows_with_pulse_flux": int(nz.sum()), "rows_with_mass_flux": int(mnz.sum()),
                     "rows_with_clear_donor_pulse": int(clear.sum()), "nonzero_pulse_flux_on_clear_rows": nonzero_on_clear,
                     "periodic_face": periodic_face, "rows": rows,
                     "mass_flux_sign": float(torch.sign(Fm[mnz]).mean()) if mnz.any() else 0.0,
                     "pulse_flux_has_mass_flux_sign": mass_sign_ok,
                     "pulse_transfer_over_donor_cap_max": cap_ratio, "pulse_transfer_within_donor": cap_ratio <= 1.0,
                     "uniform_flux_over_mass_flux_vs_r0_max_rel": uni_ratio_err,
                     "uniform_ratio_limit": k_face * u_face, "uniform_ratio_pass": uni_ratio_err <= k_face * u_face,
                     "uniform_ratio_limit_basis": "k_face * u_face, u_face = unit roundoff of the face-flux dtype (FP32 under the key, FP64 off)",
                     "pulse_flux_over_donor_cell_flux": {"min": float(donor_cell_ratio.min()), "max": float(donor_cell_ratio.max())} if dcnz.any() else None,
                     "both_sides_of_face_agree": face_agree,
                     "donor_block_cell": [di, dj - ng], "face_x2": XB}
        s = s_all()
        B = a.bound * rho_all()
        exc = ((s - B) / ulp_p(B)).max().item()
        worst_excess_ulp = max(worst_excess_ulp, exc)
        bound_viol += int((s > B + k_p * ulp_p(B)).sum())
        mn = float(cat2([owned(st["scalar_s"]) for st in states]).min()); min_s = min(min_s, mn)
        neg_cells += int((cat2([owned(st["scalar_s"]) for st in states]) < 0).sum())
    redo = mesh.check_redo(states)
    assert redo == 0, f"step {n}: check_redo={redo}"
    D_hist.append(dep_frac())
    if n == 1:
        pI = block_inventory(1)
        dI = [pI[i] - pulse_I0_blocks[i] for i in range(len(blocks))]
        Ip = sum(pulse_I0_blocks)
        if a.nb2 == 2:
            up, down = (0, 1) if a.wind > 0 else (1, 0)
            first["step1_pulse_block_inventory"] = {"initial": pulse_I0_blocks, "after": pI,
                "upwind_block": up, "downwind_block": down,
                "downwind_gain_rel": dI[down] / Ip, "upwind_loss_rel": -dI[up] / Ip,
                "sum_rel": (dI[0] + dI[1]) / Ip, "sum_limit": 16 * u_p,
                "exchange_balanced": abs(dI[0] + dI[1]) / Ip <= 16 * u_p, "downwind_gain_positive": dI[down] > 0}
    if n in (1, a.steps):
        I = inventory()
        inv_rel = [abs(I[j] - I0[j]) / abs(I0[j]) for j in range(2)]
        r = s_all()[0] / rho_all()
        drift = float((r / r0_ref - 1.0).abs().max())
        lim_inv = 16 * u_p if n == 1 else 160 * u_p
        lim_drift = 64 * u_p if n == 1 else 640 * u_p
        k = 64 if n == 1 else 640
        cell_drift = float((r / r_cell0 - 1.0).abs().max())
        D0N, D1N = max(D_hist[: n + 1]), max(D_hist[1: n + 1])
        if a.arm == "keyon32":
            lim, lim1 = k * (u64 + u32 * D0N), k * (u64 + u32 * D1N)
        elif a.arm == "keyon32tr32":
            lim = lim1 = k * u32
        else:
            lim = lim1 = k * u64
        report[f"N{n}"] = {"inventory_rel": inv_rel, "inventory_limit": lim_inv,
                           "inventory_pass": all(v <= lim_inv for v in inv_rel),
                           "uniform_drift": drift, "drift_limit": lim_drift, "drift_pass": drift <= lim_drift,
                           "rule_cell_drift": cell_drift, "rule_D_0N": D0N, "rule_D_1N": D1N,
                           "rule_limit_D0N": lim, "rule_limit_D1N": lim1,
                           "rule_headroom_D0N": lim / cell_drift if cell_drift > 0 else math.inf,
                           "rule_pass_D0N": cell_drift <= lim, "rule_pass_D1N": cell_drift <= lim1,
                           "pulse_block_inventory": block_inventory(1),
                           "pulse_fraction_downwind": (block_inventory(1)[1 if a.wind > 0 else 0] / sum(block_inventory(1))) if a.nb2 == 2 else None,
                           "dt": float(dt), "time_s": t_phys, "distance_m": abs(a.wind) * t_phys}
hits = int(sum(int(b.buffer("scalar.positivity_hits").sum()) for b in blocks))
res = {"arm": a.arm, "device": a.device, "steps": a.steps, "bound": a.bound, "r0": a.r0, "wind": a.wind,
       "nb2": a.nb2, "nblocks": len(blocks), "deck_sha256": deck_sha,
       "hydro_u_dtype": str(states[0]["hydro_u"].dtype), "scalar_s_dtype": str(tdt), "u_p": u_p, "k_p": k_p,
       "u_p_basis": "u_p = unit roundoff of the tracer dtype (inventories, lost == gained, bounds); the face-ratio check uses u_face = roundoff of the face-flux dtype",
       "I0": I0, "pulse_centre_x2": xc, "face_x2": XB, "pulse_r_max_over_b_step0": r_max_over_b_step0,
       "first_transfer": first, "gates": report,
       "bounds": {"min_s": min_s, "negative_cells": neg_cells, "worst_excess_ulp": worst_excess_ulp,
                  "violations_over_k_ulp": bound_viol, "positivity_hits": hits,
                  "pass": neg_cells == 0 and bound_viol == 0},
       "rule": {"N0_offset_vs_input_r0": n0_offset_vs_input, "N0_offset_vs_mean_r0": n0_offset_vs_mean,
                "D_step0": D_hist[0], "pass_D0N": all(report[k_]["rule_pass_D0N"] for k_ in report),
                "pass_D1N": all(report[k_]["rule_pass_D1N"] for k_ in report)},
       "wall_s": time.time() - t0, "anomaly": bool(blocks[0].anomaly())}
res["all_pass"] = (all(report[k_]["inventory_pass"] for k_ in report) and res["bounds"]["pass"]
                   and res["rule"]["pass_D0N"] and first["pulse_flux_has_mass_flux_sign"]
                   and first["pulse_transfer_within_donor"] and first["uniform_ratio_pass"]
                   and first["nonzero_pulse_flux_on_clear_rows"]
                   and (a.nb2 == 1 or (first["step1_pulse_block_inventory"]["exchange_balanced"]
                                       and first["step1_pulse_block_inventory"]["downwind_gain_positive"])))
print(json.dumps(res, indent=1))
print("L4BB_RESULT", a.arm, a.device, f"nb2={a.nb2}", f"wind={a.wind:+g}", "PASS" if res["all_pass"] else "FAIL")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
if a.state_out:
    torch.save({"scalar_s": s_all().cpu(), "hydro_u": cat2([owned(st["hydro_u"].double()) for st in states]).cpu(),
                "rho_d": rho_all().cpu()}, a.state_out)
