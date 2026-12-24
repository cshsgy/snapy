"""Reuse on/off at 25cf3931: per-step summed kernel time for steps 3..12 from the nsys sqlite files, split into
column solve (snap::CudaColumns ... VicParams<N,threads>, the templated solve/resolve/redistribute kernels),
assembly (the untemplated snap::CudaColumns ... VicParams kernel) and everything else; launches per step; plus the
eager and cuda-graph wall times from the driver summaries. Usage: python3 -I analyze_reuse15.py <out dir>."""
import sys, os, re, json, glob, sqlite3, collections, statistics as st
O = sys.argv[1]

def kkey(kn):
    m = re.search(r'snap::CudaColumns::(columns|cells)<\(int\)(\d+)(?:, \(int\)(\d+))?', kn)
    if m: return f"CudaColumns::{m.group(1)}<{m.group(2)}{',' + m.group(3) if m.group(3) else ''}>"
    m = re.match(r'(?:void )?([A-Za-z_:<>]+?)<', kn)
    return (m.group(1) if m else kn)[:70]

def per_step(db_path):
    """Per NVTX step: (total, solve, assembly, rest, launches) in ms, plus per-step per-kernel sums keyed by kkey."""
    db = sqlite3.connect(db_path); c = db.cursor()
    strings = {r[0]: r[1] for r in c.execute('select id,value from StringIds')}
    rng = collections.defaultdict(list)
    for s_, e, tid, txt, tid2 in c.execute('select start,end,globalTid,text,textId from NVTX_EVENTS'):
        name = txt if txt else strings.get(tid2, '')
        m = re.match(r"step(\d+)/stage(\d)$", name or "")
        if m and e: rng[int(m.group(1))].append((s_, e))
    kern = {r[2]: (r[0], r[1], strings.get(r[3], '')) for r in c.execute('select start,end,correlationId,demangledName from CUPTI_ACTIVITY_KIND_KERNEL')}
    launches = sorted((r[0], r[1]) for r in c.execute('select start,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME') if r[1] in kern)
    out = {}; per_k = {}
    for sn in sorted(rng):
        tot = solve = asm = 0.0; n = 0; names = collections.defaultdict(lambda: [0.0, 0])
        for (s_, e) in rng[sn]:
            for ls, cid in launches:
                if s_ <= ls <= e:
                    ks, ke, kn = kern[cid]; d = (ke - ks) / 1e6; tot += d; n += 1
                    if 'snap::CudaColumns::columns<' in kn: solve += d
                    elif 'snap::CudaColumns::cells<' in kn: asm += d
                    k = kkey(kn); names[k][0] += d; names[k][1] += 1
        out[sn] = (tot, solve, asm, tot - solve - asm, n); per_k[sn] = names
    return out, per_k

def summarise(tag, files):
    rows = []
    for f in files:
        ps, per_k = per_step(f); steps = sorted(ps); sel = steps[2:12] if len(steps) >= 12 else steps[2:]
        t = [ps[s_][0] for s_ in sel]; so = [ps[s_][1] for s_ in sel]; a = [ps[s_][2] for s_ in sel]; r = [ps[s_][3] for s_ in sel]; n = [ps[s_][4] for s_ in sel]
        rows.append((os.path.basename(f), st.mean(t), st.pstdev(t), st.mean(so), st.mean(a), st.mean(r), st.mean(n), len(sel)))
        print(f"{tag} {os.path.basename(f)}: steps {sel[0]}..{sel[-1]} ({len(sel)}): total {st.mean(t):.1f} (sd {st.pstdev(t):.1f}, min {min(t):.1f}, max {max(t):.1f}) | solve (columns<>) {st.mean(so):.1f} | assembly (cells<>) {st.mean(a):.1f} | rest {st.mean(r):.1f} | launches/step {st.mean(n):.0f}")
        agg = collections.defaultdict(lambda: [0.0, 0])
        for s_ in sel:
            for k, (ms, cnt) in per_k[s_].items(): agg[k][0] += ms; agg[k][1] += cnt
        top = sorted(agg.items(), key=lambda kv: -kv[1][0])[:10]
        for k, (ms, cnt) in top: print(f"    {k} | {ms/len(sel):.2f} ms/step ({cnt/len(sel):.0f} launches/step, mean over steps {sel[0]}..{sel[-1]})")
    return rows

on = summarise('ON ', sorted(glob.glob(f'{O}/nsys_on_r*.sqlite'))); off = summarise('OFF', sorted(glob.glob(f'{O}/nsys_off_r*.sqlite')))
if on and off:
    m = lambda rows, i: st.mean(r[i] for r in rows)
    print(f"KERNEL  on {m(on,1):.1f} ms/step (repeats {', '.join(f'{r[1]:.1f}' for r in on)}) | off {m(off,1):.1f} (repeats {', '.join(f'{r[1]:.1f}' for r in off)}) | saving {m(off,1)-m(on,1):.1f} ms = {100*(m(off,1)-m(on,1))/m(off,1):.1f} % of off")
    print(f"SPLIT   solve (columns<>) {m(off,3)-m(on,3):+.1f} | assembly (cells<>) {m(off,4)-m(on,4):+.1f} | rest {m(off,5)-m(on,5):+.1f} ms/step (off minus on) | per arm: on solve {m(on,3):.1f} asm {m(on,4):.1f} rest {m(on,5):.1f}; off solve {m(off,3):.1f} asm {m(off,4):.1f} rest {m(off,5):.1f} | launches/step on {m(on,6):.0f} off {m(off,6):.0f}")

def walls(pattern):
    """Per run: steps, wall_seconds from summary.json, and ms/step from the per-step csv log excluding the first two steps."""
    vals = {}
    for d in sorted(glob.glob(f'{O}/{pattern}')):
        f = os.path.join(d, 'summary.json')
        if not os.path.exists(f): continue
        s = json.load(open(f)); per = None
        for c in glob.glob(os.path.join(d, '*.csv')) + glob.glob(os.path.join(d, '*log*')):
            try:
                rows = [l.strip().split(',') for l in open(c) if re.match(r'^\d+,', l)]
                # steps.csv is opened in append mode, so a redone run appends a second segment; keep the LAST segment
                # (a segment starts where the cycle number is not greater than the previous row's)
                seg = []
                for r in rows:
                    if seg and int(r[0]) <= int(seg[-1][0]): seg = []
                    seg.append(r)
                w = [float(r[5]) for r in seg]
                if len(w) > 3: per = [1000 * (w[i] - w[i - 1]) for i in range(3, len(w))]; break
            except Exception: pass
        vals[os.path.basename(d)] = dict(steps=s.get('steps'), wall_s=round(s.get('wall_seconds', 0), 3), retries=s.get('retries'),
                                          ms_per_step_after2=(round(st.mean(per), 2) if per else None), sd=(round(st.pstdev(per), 2) if per else None), n=(len(per) if per else 0))
    return vals
for kind in ('eager', 'graph'):
    table = {}
    for arm in ('on', 'off'):
        v = walls(f'{kind}_{arm}_r*'); table[arm] = [x['ms_per_step_after2'] for x in v.values() if x['ms_per_step_after2'] is not None]
        for k, x in v.items(): print(f"WALL {kind} {k}: {json.dumps(x)}")
    if table['on'] and table['off']:
        mo, mf = st.median(table['on']), st.median(table['off'])
        print(f"WALL-SUMMARY {kind}: on median {mo:.1f} ms/step (min {min(table['on']):.1f}, max {max(table['on']):.1f}) | off median {mf:.1f} (min {min(table['off']):.1f}, max {max(table['off']):.1f}) | saving {mf-mo:.1f} ms = {100*(mf-mo)/mf:.1f} % of off")
