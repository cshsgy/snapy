import json, sys
from pathlib import Path
Q = Path(sys.argv[1]); R = Q / "results"
def load(t): return json.load(open(R / f"{t}.json"))
L = ["# #419 L4.3 block-boundary / flux-reversal checks at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5 (tree == (a) 4a81816b)\n",
     "Script bb_l4.py (sha256 568396137051090b..., as committed at f2435074; the copy in this directory, c873d5f99ea6da56..., adds recording fields only; scoring = gates_l4_rule.py 728e28a8 semantics on a two-block snapy.Mesh). Deck: dry rule-pass deck widened to 32x8 (x2 0-3.2 km, periodic), no bubble, uniform u2 = +/-10 m/s, nb2 = 2 (block face at x2 = 1.6 km) or 1 (control); pulse (radius 600 m, peak at b) touching the face on the upwind side. 100 steps, cfl 0.9.",
     "Command: `python bb_l4.py --snapy <tree> --arm <arm> --device <cpu|cuda> --nb2 <2|1> --wind <10|-10> --steps 100 --out <json> --state-out <pt>`; CPU once, CUDA (L40S) twice.\n",
     "## Step 1, first RK stage, at the block face (nb2 = 2)\n",
     "| arm | device | wind | dt (s) | rows w/ pulse flux | pulse flux sign == mass flux sign | pulse transfer / donor cap (max) | uniform flux/mass flux vs r0 (max rel) | limit | pulse flux / donor-cell flux (min-max) | both sides agree |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
arms = ["keyoff64", "keyon32", "keyon32tr32"]
for arm in arms:
    for dev, suf in [("cpu", "cpu"), ("cuda", "cuda_run1")]:
        for w, ws in [("p", "+10"), ("m", "-10")]:
            d = load(f"{arm}_{w}_nb2_{suf}"); f = d["first_transfer"]; dc = f["pulse_flux_over_donor_cell_flux"]; ag = f["both_sides_of_face_agree"]
            L.append(f"| {arm} | {dev} | {ws} | {f['dt']:.4f} | {f['rows_with_pulse_flux']} | {f['pulse_flux_has_mass_flux_sign']} | {f['pulse_transfer_over_donor_cap_max']:.3e} | {f['uniform_flux_over_mass_flux_vs_r0_max_rel']:.3e} | {f['uniform_ratio_limit']:.2e} ({'pass' if f['uniform_ratio_pass'] else 'FAIL'}) | {dc['min']:.3f}-{dc['max']:.3f} | F2 {ag['scalar_F2_max_abs_diff']:.1e}, mass {ag['mass_max_abs_diff']:.1e} |")
L += ["\nUniform-ratio limit = k_face * u_face with u_face the unit roundoff of the face-flux dtype: 2 u_64 for keyoff64, 8 u_32 for the key-on arms (scalar.cpp forms the face ratio from policy.cast(kFlux, u)). The pulse flux / donor-cell flux column is weno5's face value against the donor cell average, a number only.\n",
      "## Step 1 pulse exchange between the blocks (nb2 = 2)\n",
      "| arm | device | wind | upwind -> downwind | downwind gain (rel. to pulse inventory) | upwind loss | sum (rel) | limit 16 u_p | balanced | gain > 0 |", "|---|---|---|---|---|---|---|---|---|---|"]
for arm in arms:
    for dev, suf in [("cpu", "cpu"), ("cuda", "cuda_run1")]:
        for w, ws in [("p", "+10"), ("m", "-10")]:
            b = load(f"{arm}_{w}_nb2_{suf}")["first_transfer"]["step1_pulse_block_inventory"]
            L.append(f"| {arm} | {dev} | {ws} | {b['upwind_block']} -> {b['downwind_block']} | {b['downwind_gain_rel']:.4e} | {b['upwind_loss_rel']:.4e} | {b['sum_rel']:.2e} | {b['sum_limit']:.2e} | {b['exchange_balanced']} | {b['downwind_gain_positive']} |")
L += ["\n## Gates at N = 1 and N = 100 over all owned cells (nb2 = 2)\n",
      "| arm | device | wind | N | gate 1 inv (uniform, pulse) | gate 3 neg / viol / census | rule cell drift | D 0..N | D 1..N | limit | headroom | pass | plain drift (old limit) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for arm in arms:
    for dev, suf in [("cpu", "cpu"), ("cuda", "cuda_run1")]:
        for w, ws in [("p", "+10"), ("m", "-10")]:
            d = load(f"{arm}_{w}_nb2_{suf}")
            for n in ["N1", "N100"]:
                g = d["gates"][n]; bo = d["bounds"]
                L.append(f"| {arm} | {dev} | {ws} | {n[1:]} | {g['inventory_rel'][0]:.1e}, {g['inventory_rel'][1]:.1e} ({'pass' if g['inventory_pass'] else 'FAIL'}) | {bo['negative_cells']} / {bo['violations_over_k_ulp']} / {bo['positivity_hits']} | {g['rule_cell_drift']:.3e} | {g['rule_D_0N']:.4e} | {g['rule_D_1N']:.4e} | {g['rule_limit_D0N']:.2e} | {g['rule_headroom_D0N']:.0f}x | {g['rule_pass_D0N']}/{g['rule_pass_D1N']} | {g['uniform_drift']:.2e} ({'pass' if g['drift_pass'] else 'fail'}) |")
L += ["\nN=0 seeding offsets (uniform tracer, vs mean r0): " + ", ".join(f"{arm} {load(f'{arm}_p_nb2_cpu')['rule']['N0_offset_vs_mean_r0']:.3e}" for arm in arms) + ".",
      "\n## Block-boundary effect and reproducibility\n", "```"]
L += (R / "compare.txt").read_text().splitlines()
L += ["```", "\nAll-pass flags: " + ", ".join(f"{t} {load(t)['all_pass']}" for t in sorted(p.stem for p in R.glob('*_nb*.json')))]
(R / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
