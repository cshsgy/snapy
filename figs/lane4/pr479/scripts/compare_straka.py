# L4.3 moving-Straka comparisons at the fixed time: FP32 arms vs keyon64 (limits), keyon64 vs total64 (reported).
import json, sys, torch
from pathlib import Path
Q = Path(sys.argv[1]); dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
names = ["profile", "uniform", "pulse"]
def load(arm): return torch.load(Q / "states" / f"straka_{arm}_{dev}.pt")
def norms(A, B):
    vol = B["vol"]; out = {}
    for j, nm in enumerate(names):
        d = A["ratios"][j] - B["ratios"][j]
        l2 = float(torch.sqrt((vol * d * d).sum()) / torch.sqrt((vol * B["ratios"][j] ** 2).sum()))
        out[nm] = {"vol_weighted_rel_L2": l2, "max_abs_ratio_error": float(d.abs().max()),
                   "initial_range": float(B["r_init"][j].max() - B["r_init"][j].min())}
    # per conserved row: max |diff| over cells divided by that row's max |value| (rows with near-zero totals,
    # such as momentum, are not divided cell by cell)
    rows = []
    for k in range(B["hydro_u_total"].shape[0]):
        dk = float((A["hydro_u_total"][k] - B["hydro_u_total"][k]).abs().max()); sk = float(B["hydro_u_total"][k].abs().max())
        rows.append(dk / sk if sk > 0 else dk)
    out["hydro_u_total_rowwise_max_abs_over_row_max"] = rows
    return out
res = {}
ref = load("keyon64"); tot = load("total64")
for arm in ["keyon32", "keyon32tr32"]:
    A = load(arm); nr = norms(A, ref)
    for nm in names:
        rng = nr[nm]["initial_range"]
        nr[nm]["L2_limit"] = 2.0e-4; nr[nm]["L2_pass"] = nr[nm]["vol_weighted_rel_L2"] <= 2.0e-4
        nr[nm]["max_limit"] = 1.0e-3 * rng if rng > 0 else None
        nr[nm]["max_pass"] = (nr[nm]["max_abs_ratio_error"] <= 1.0e-3 * rng) if rng > 0 else None
    res[f"{arm}_vs_keyon64"] = nr
    print(f"{arm} vs keyon64 ({dev}): " + "; ".join(f"{nm}: L2 {nr[nm]['vol_weighted_rel_L2']:.3e} ({'pass' if nr[nm]['L2_pass'] else 'FAIL'}), max {nr[nm]['max_abs_ratio_error']:.3e}" + (f" vs {nr[nm]['max_limit']:.1e} ({'pass' if nr[nm]['max_pass'] else 'FAIL'})" if nr[nm]['max_limit'] else " (uniform: no range)") for nm in names))
nr = norms(ref, tot); res["keyon64_vs_total64"] = nr
print(f"keyon64 vs total64 ({dev}): " + "; ".join(f"{nm}: L2 {nr[nm]['vol_weighted_rel_L2']:.3e}, max {nr[nm]['max_abs_ratio_error']:.3e}" for nm in names) + f"; hydro rows max|diff|/max|row| {['%.2e' % v for v in nr['hydro_u_total_rowwise_max_abs_over_row_max']]}")
(Q / "results" / f"compare_straka_{dev}.json").write_text(json.dumps(res, indent=1))
