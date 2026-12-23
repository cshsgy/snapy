#!/usr/bin/env python3
"""prefix_summary.md: idle-GPU timing head vs main, rest step-1 location, saved caab0612 states."""
import json, os, glob, statistics as st
Q = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(Q, "results", "prefix"); S = os.path.join(Q, "states", "prefix")
def J(n):
    p = os.path.join(R, n); return json.load(open(p)) if os.path.exists(p) else None
out = []; P = out.append
P("# #479 pre-fix extras at caab0612 (head) vs main 29df4491, L40S idle (nothing else on the card or host)\n")
P("## 1. Six-panel sphere, head and main alternating, ms per step after warm-up (captures / replays / graphs in brackets)\n")
P("| arm | 10 steps head | 10 steps main | 50 steps head r1 r2 r3 (mean ± spread) | 50 steps main r1 r2 r3 (mean ± spread) |")
P("|---|---|---|---|---|")
def fmt(g): return "-" if g is None else f"{g['ms_per_step_after_warmup']:.1f} [{g['report_end']['captures']}/{g['report_end']['replays']}/{g['report_end']['graphs']}]"
def series(prefix):
    v = [J(f"{prefix}_r{r}.json") for r in (1, 2, 3)]; v = [x for x in v if x]
    if not v: return "-"
    ms = [x["ms_per_step_after_warmup"] for x in v]; caps = sorted({x["report_end"]["captures"] for x in v})
    spread = (max(ms) - min(ms)) / 2 if len(ms) > 1 else 0.0
    return " ".join(f"{m:.1f}" for m in ms) + f" ({st.mean(ms):.1f} ± {spread:.1f}) [captures {','.join(map(str, caps))}]"
for arm in ("keyon32", "keyon64", "keyoff64", "keyon32tr32"):
    P(f"| {arm} | {fmt(J(f'seam_idle_head_{arm}.json'))} | {fmt(J(f'seam_idle_main_{arm}.json'))} | {series(f'seam_long_head_{arm}')} | {series(f'seam_long_main_{arm}')} |")
P("")
P("## 2. Straka single block, 20 steps, head and main alternating\n")
P("| arm | head ms/step [captures/replays/graphs] | main |")
P("|---|---|---|")
for arm in ("keyon64", "keyoff64", "keyon32tr32", "keyon32"):
    P(f"| {arm} | {fmt(J(f'graph_idle_head_{arm}.json'))} | {fmt(J(f'graph_idle_main_{arm}.json'))} |")
P("")
P("## 3. Rest step-1 change: where (zero-departure rest, 5 steps)\n")
P("| run | full-array max rel | uniform row: ghost cells / owned cells changed / max rel owned / x1 of argmax | profile row: ghost / owned | hydro_u bits | scalar_s bits unchanged after step 1 |")
P("|---|---|---|---|---|---|")
for n in ("rr_where_head_keyon32", "rr_where_main_keyon32", "rr_where_head_keyon32_cuda", "rr_where_head_keyon32tr32", "rr_where_main_keyon32tr32"):
    r = J(n + ".json")
    if r is None: continue
    rs = r["rest"]; w = rs["step1_where"]; u = w["uniform"]; pr = w["profile"]
    P(f"| {n[9:]} | {rs['uniform_row_step1_change']['max_rel']:.3e} | {u['ghost_cells_changed']} / {u['owned_cells_changed']} of {u['owned_cells_total']} / {u['rel_at_argmax']:.2e} / {u['argmax_x1v_m']:.0f} m | {pr['ghost_cells_changed']} / {pr['owned_cells_changed']} | {'same' if rs['hydro_u_bits_unchanged'] else 'changed'} | {rs['scalar_s_bits_unchanged_after_step1']} |")
P("")
P("## 4. Saved caab0612 final states for the fix-head bitwise comparison (states/prefix, kept locally; sizes in bytes)\n")
P("| file | bytes | deck sha256 (from the JSON) |")
P("|---|---|---|")
for f in sorted(glob.glob(os.path.join(S, "*.pt"))):
    b = os.path.basename(f); sha = "-"
    j = None
    if b.startswith("gates_"):
        parts = b[6:-3].split("_"); j = J(f"gates_state_{parts[0]}_{parts[1]}_{parts[2]}.json")
    elif b.startswith("straka_short_"):
        j = J(b[:-3] + ".json")
    elif b.startswith("seam_idle_"):
        j = J(b[:-3] + ".json")
    if j and "deck_sha256" in j: sha = j["deck_sha256"][:16]
    P(f"| {b} | {os.path.getsize(f)} | {sha} |")
open(os.path.join(Q, "prefix_summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
