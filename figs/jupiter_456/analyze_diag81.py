"""Parse VICCLAMP/ARGMAX/REDO lines of the diag runs; locate clamped columns by matching w0,w1 against dumped stage inputs."""
import re, sys, os, glob, json, torch
D = "runs_diag81"; g = 3
def parse(name):
    log = open(f"{D}/{name}/run.log").read().splitlines()
    ev = []; cur_cycle = None; cur_retry = 0
    for l in log:
        m = re.match(r"^(STEP|REDO) cycle=(\d+)", l)
        if m: cur_cycle = int(m.group(2)); 
        if l.startswith("REDO"): cur_retry = int(re.search(r"retries=(\d+)", l).group(1))
        if l.startswith("VICCLAMP"):
            kv = dict(x.split("=") for x in l.split()[1:]); kv = {k: float(v) if k not in ("br","i","nl") else int(v) for k, v in kv.items()}
            kv["after_cycle"] = cur_cycle; ev.append(kv)
    redo = [l for l in log if l.startswith("REDO")]; arg = [l for l in log if l.startswith("ARGMAX") and "global" in l]
    steps = [l for l in log if l.startswith("STEP")]
    return ev, redo, arg, steps
def locate(name, cycles, w0, w1):
    """find (file, block, k, j) whose interior W(IDN,0),W(IDN,1) match."""
    hits = []
    for f in sorted(glob.glob(f"{D}/{name}/dumps/w_c*_*.pt")):
        ws = torch.load(f, map_location="cpu", weights_only=True)
        for b, w in enumerate(ws):
            rho = w[0, g:-g, g:-g, g:-g]  # (k,j,i)
            d = (rho[..., 0] - w0).abs() + (rho[..., 1] - w1).abs()
            idx = int(d.argmin()); kk, jj = divmod(idx, d.shape[1]); dm = float(d.flatten()[idx])
            if dm < 1e-9 * max(abs(w0), 1e-30): hits.append((os.path.basename(f), b, kk, jj, dm))
    return hits
for name in ["f15_c78_on", "f15_c78_off", "sub_c23_on", "sub_c23_skip26", "sub_c23_skip25", "sub_c23_off", "sub_c23_noop"]:
    if not os.path.exists(f"{D}/{name}/run.log"): continue
    ev, redo, arg, steps = parse(name)
    print(f"\n=== {name}: {len(steps)} accepted steps, {len(redo)} REDO, {len(ev)} VICCLAMP lines")
    for l in redo: print("  ", l[:90])
    for l in steps: print("  ", l[:150])
    for l in arg: print("  ", l)
    br = {}; pos = neg = 0
    for e in ev:
        br[e["br"]] = br.get(e["br"], 0) + 1
        if e["br"] & 2: (pos := pos + 1) if e["wouldbe_up"] > 0 else (neg := neg + 1)
    print(f"   branches {br}; branch-2 events with would-be mass of the upper cell > 0 (false rejection per #484): {pos}, <= 0 (real emptying): {neg}")
    for e in ev[:12]:
        print(f"   br={e['br']} level i={e['i']} (upper cell {e['i']+1}): start_up={e['start_up']:.4e} availup_raw={e['availup_raw']:.4e} q_req={e['q_req']:.4e} (clamped to {e['q']:.4e}) q2_req(inflow from above)={e['q2_req']:.4e} -> wouldbe_up={e['wouldbe_up']:.4e} ({e['wouldbe_up']/max(e['start_up'],1e-300)*100:.1f}% of start); lower cell avail={e['avail']:.4e} wouldbe_lo={e['wouldbe_lo']:.4e}; w0={e['w0']:.6e} w1={e['w1']:.6e}")
        hits = locate(name, None, e["w0"], e["w1"])
        if hits:
            seen = set(); 
            for h in hits:
                key = (h[1], h[2], h[3])
                if key in seen: continue
                seen.add(key); print(f"      column match: block {h[1]} k={h[2]} j={h[3]} (first in {h[0]}, |diff| {h[4]:.1e})")
        else: print("      column: no match in dumps")
