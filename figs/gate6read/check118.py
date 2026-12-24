"""Check the record's section 9 tables (72 + 46 rows): for each row (Quantity | Recorded | Reproduced | Abs | Rel | Source file:line | Outcome)
(a) the cited source line holds the Recorded value, (b) the Reproduced value occurs as a leaf of the four-thread scorer output,
(c) abs/rel recomputed from the two numbers agree with the table and lie within the record's tolerances
(1e-9 relative generally, 1e-6 for mean errors, 1e-7 for gap orders). tables.md is NOT used. Usage: python3 -I check118.py <record.md> <srcdir> <4thread.json>"""
import sys, re, json, math
rec, srcdir, four = sys.argv[1:4]
def flat(o, pre=''):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items(): out.update(flat(v, f"{pre}/{k}" if pre else str(k)))
    elif isinstance(o, list):
        for i, v in enumerate(o): out.update(flat(v, f"{pre}[{i}]"))
    elif isinstance(o, bool): pass
    elif isinstance(o, (int, float)): out[pre] = float(o)
    return out
F = flat(json.load(open(four))); fourvals = {}
for k, v in F.items(): fourvals.setdefault(v, []).append(k)
text = open(rec).read(); sec9 = text[text.index('## 9. All values'):]
groups = re.split(r'\n\*\*([ABC])\. ', sec9)
rows = []; cur = None
for line in sec9.splitlines():
    m = re.match(r'^\*\*([ABC])\. ', line)
    if m: cur = m.group(1); continue
    if line.startswith('| ') and not line.startswith('| Quantity') and not line.startswith('|---'):
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) >= 7 and re.match(r'^[a-z_0-9.]+:\d+$', cells[5]): rows.append((cur, cells))
srcs = {}
def src_line(spec):
    f, n = spec.split(':'); n = int(n)
    if f not in srcs: srcs[f] = open(f"{srcdir}/{f}").read().splitlines()
    return srcs[f][n - 1] if n - 1 < len(srcs[f]) else None
NUM = re.compile(r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')
ok = {'src': 0, 'four': 0, 'diff': 0, 'tol': 0}; bad = []; n = 0; by_group = {}
for g, c in rows:
    n += 1; by_group[g] = by_group.get(g, 0) + 1
    q, recd, repd, ab, rl, spec, out = c[:7]
    rv = float(recd); pv = float(repd)
    line = src_line(spec); nums = [float(x) for x in NUM.findall(line or '')] if line else []
    a_ok = any(x == rv for x in nums)
    b_ok = pv in fourvals
    ad = abs(rv - pv); rd = ad / abs(rv) if rv != 0 else (0.0 if ad == 0 else float('inf'))
    def close(x, y): return (x == 0 and y == 0) or (x > 0 and y > 0 and abs(math.log10(x) - math.log10(y)) < 0.12)
    c_ok = close(float(ab), ad) and close(float(rl), rd)
    tol = 1e-6 if 'mean' in q else (1e-7 if 'order' in q else 1e-9)
    t_ok = rd <= tol
    for key, v in (('src', a_ok), ('four', b_ok), ('diff', c_ok), ('tol', t_ok)): ok[key] += v
    if not (a_ok and b_ok and c_ok and t_ok): bad.append((g, q, spec, a_ok, b_ok, c_ok, t_ok, recd, repd, nums[:3], fourvals.get(pv, [])[:2]))
print(f"rows parsed: {n} by group {by_group}")
print(f"source line holds Recorded: {ok['src']}/{n} | Reproduced found in 4-thread output: {ok['four']}/{n} | abs/rel as in table: {ok['diff']}/{n} | within tolerance: {ok['tol']}/{n}")
for b in bad: print("  MISMATCH", b)
# the 4-thread keys matched per row (sanity: do the names correspond?)
unmatched = [(g, c[0], c[5]) for g, c in rows if float(c[2]) not in fourvals]
print("rows whose Reproduced value is absent from the 4-thread output:", unmatched[:10])
