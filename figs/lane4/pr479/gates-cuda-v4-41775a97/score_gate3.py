"""score_gate3.py: apply section 13 of lane4-gate3-allowance-derivation.md (41775a97) to gates_419_v4.py JSONs.
A(N) = R (S + N K) with the S, K rows of the note's result table (d = 2); pass if the condition holds, X is valid
(shadow_equal = replay_exact = stages), excess <= A(N) at N = 1 and 100, and (proposed) E_n <= S + K + 2 u64 for every step <= N.
The control (--no-bound) must break A(N) of the bounded run of the same arm. python score_gate3.py out/v4_bound_*.json [--control out/v4_bound_control.json]"""
import json, sys, math
u32, u64, d = 2. ** -24, 2. ** -53, 2
def SK(arm, C, X, D):
    if arm == "keyoff64": return 2 * u64, (10.34 + (7.84 + d) * C + (8.84 + d) * X) * u64
    if arm == "keyon64": return 4 * u64, (5.17 * (1 + D) + (7.84 + d) * C + (8.84 + d) * X) * u64
    if arm == "keyon32": return (1 + 2 * D) * u32 + 4 * u64, (3.67 * D + (12.5 + d) * C) * u32 + (5.17 + 3 * C + (8.84 + d) * X) * u64
    if arm == "keyon32tr32": return 3 * u32 + 2 * u64, (3.67 * (1 + D) + (11.5 + d) * (C + X)) * u32
    raise ValueError(arm)
args = sys.argv[1:]; ci = args.index("--control") if "--control" in args else len(args)
files = args[:ci]; controls = {json.load(open(c))["arm"]: json.load(open(c)) for c in args[ci + 1:]}
A_of = {}
print("| arm | N | C | X | C_s | C+C_s | cond | X valid | D | R | A(N) | excess | excess/A | A(N) pass | E_max | S+K+2u64 | per-step pass |"); print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in files:
    j = json.load(open(f)); arm = j["arm"]; g = j["gate3_record"]; ff = j["face_flux"]["through_step"]; E = g["E_n"]
    for N in (1, 100):
        t = g["through_step"][str(N)]; fx = ff[str(N)]; valid = fx["shadow_equal"] == fx["stages"] == fx["replay_exact"] and fx["shadow_equal_at_start"]
        S, K = SK(arm, t["C"], t["X"], t["D"]); A = t["R"] * (S + N * K); A_of[(arm, N)] = A
        ex = t["excess"]; lim = S + K + 2 * u64; emax = max(E[:N]); ps = all(e <= lim for e in E[:N])
        print(f"| {arm} | {N} | {t['C']:.4f} | {t['X']:.4f} | {t['C_s_after']:.4f} | {t['C_plus_C_s_after']:.4f} | {t['condition_met']} | {valid} ({fx['shadow_equal']}/{fx['replay_exact']}/{fx['stages']}) | {t['D']:.3e} | {t['R']:.4f} | {A:.3e} | {ex:.3e} | {ex / A:.3f} | {'PASS' if ex <= A and t['condition_met'] and valid else 'FAIL' if valid and t['condition_met'] else 'NOT SCORED'} | {emax:.3e} | {lim:.3e} | {'PASS' if ps else 'FAIL'} |")
for arm, c in controls.items():
    g = c["gate3_record"]
    for N in (1, 100):
        ex = g["through_step"][str(N)]["excess"]; A = A_of.get((arm, N))
        print(f"control {arm} N={N}: excess {ex:.3e} vs A(N) of the bounded run {A:.3e} -> {'breaks A(N): the limiter acts' if A is not None and ex > A else 'inside A(N): upper bound NOT exercised at this N'}")
