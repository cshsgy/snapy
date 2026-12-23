# nb2=1 vs nb2=2 final owned state per (arm, wind, device, run); CUDA run1 vs run2 per case; prints max |diff|.
import sys, torch, json
from pathlib import Path
Q = Path(sys.argv[1]); S = Q / "states"
out = {}
for arm in ["keyoff64", "keyon32", "keyon32tr32"]:
    for w in ["p", "m"]:
        for dev in ["cpu", "cuda_run1", "cuda_run2"]:
            a = torch.load(S / f"{arm}_{w}_nb2_{dev}.pt"); b = torch.load(S / f"{arm}_{w}_nb1_{dev}.pt")
            d = {k: float((a[k] - b[k]).abs().max()) for k in ("scalar_s", "hydro_u", "rho_d")}
            d["bitwise"] = all(v == 0.0 for v in d.values())
            out[f"{arm}_{w}_{dev}_nb2_vs_nb1"] = d
            print(f"{arm:12s} wind {w} {dev:10s} nb2 vs nb1: scalar_s {d['scalar_s']:.3e} hydro_u {d['hydro_u']:.3e} rho_d {d['rho_d']:.3e} bitwise={d['bitwise']}")
        for nb in ["nb2", "nb1"]:
            a = torch.load(S / f"{arm}_{w}_{nb}_cuda_run1.pt"); b = torch.load(S / f"{arm}_{w}_{nb}_cuda_run2.pt")
            d = {k: float((a[k] - b[k]).abs().max()) for k in ("scalar_s", "hydro_u", "rho_d")}
            d["bitwise"] = all(v == 0.0 for v in d.values())
            out[f"{arm}_{w}_{nb}_cuda_run1_vs_run2"] = d
            print(f"{arm:12s} wind {w} {nb} cuda run1 vs run2: bitwise={d['bitwise']} max {max(d[k] for k in ('scalar_s','hydro_u','rho_d')):.3e}")
(Q / "results" / "compare.json").write_text(json.dumps(out, indent=1))
# mirror check (Jiachen 1798027394 item 2): +u2 vs -u2 per-row donor-cell ratio and |pulse flux| agree row by row
print("--- mirror +u2 vs -u2 (nb2=2), per-row pulse flux / donor-cell flux and |pulse flux|")
mir = {}
for arm in ["keyoff64", "keyon32", "keyon32tr32"]:
    for dev in ["cpu", "cuda_run1"]:
        P = json.load(open(Q / "results" / f"{arm}_p_nb2_{dev}.json")); M = json.load(open(Q / "results" / f"{arm}_m_nb2_{dev}.json"))
        rp, rm = P["first_transfer"]["rows"], M["first_transfer"]["rows"]
        fp = torch.tensor(rp["pulse_flux"], dtype=torch.float64).abs(); fm = torch.tensor(rm["pulse_flux"], dtype=torch.float64).abs()  # FP64: torch.tensor(list) defaults to FP32 and hid a 4e-15 difference
        rel = float(((fp - fm).abs() / fp.abs().clamp_min(1e-300))[fp.abs() > 0].max()) if (fp.abs() > 0).any() else 0.0
        qp = [v for v in rp["pulse_flux_over_donor_cell_flux"] if v is not None]; qm = [v for v in rm["pulse_flux_over_donor_cell_flux"] if v is not None]
        qdiff = max(abs(x - y) for x, y in zip(qp, qm)) if qp and len(qp) == len(qm) else None
        lim = P["first_transfer"]["uniform_ratio_limit"]
        mir[f"{arm}_{dev}"] = {"pulse_flux_abs_max_rel_diff": rel, "donor_cell_ratio_max_abs_diff": qdiff, "limit_k_face_u_face": lim, "pass": rel <= lim}
        print(f"{arm:12s} {dev:10s} |pulse flux| +u2 vs -u2 max rel diff {rel:.3e} (limit {lim:.2e}, pass={rel <= lim}); donor-cell ratio max |diff| {qdiff}")
out["mirror"] = mir
(Q / "results" / "compare.json").write_text(json.dumps(out, indent=1))
