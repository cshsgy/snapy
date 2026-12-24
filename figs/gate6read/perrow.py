"""Per-value output for the 138-value read: writes rows_118.csv (parts A+B) and rows_20.csv (part C) with the checks per row.
Usage: python3 -I perrow.py <record.md> <srcdir> <4thread.json> <rulesdir>"""
import sys, re, json, math, glob, os, csv
from decimal import Decimal
rec, srcdir, four, rulesdir = sys.argv[1:5]
def flat(o, pre=''):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items(): out.update(flat(v, f"{pre}/{k}" if pre else str(k)))
    elif isinstance(o, list):
        for i, v in enumerate(o): out.update(flat(v, f"{pre}[{i}]"))
    elif isinstance(o, bool): pass
    elif isinstance(o, (int, float)): out[pre] = float(o)
    return out
F = flat(json.load(open(four))); fourkeys = {}
for k, v in F.items(): fourkeys.setdefault(v, []).append(k)
allvals = set(F.values())
for f in glob.glob(os.path.join(srcdir, '*.json')): allvals |= set(flat(json.load(open(f))).values())
text = open(rec).read(); sec9 = text[text.index('## 9. All values'):]
NUM = re.compile(r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?'); files = {}
def line_of(d, spec):
    f, n = spec.split(':'); p = os.path.join(d, f)
    if p not in files: files[p] = open(p).read().splitlines()
    return files[p][int(n) - 1]
rowsAB, rowsC = [], []; cur = None
for line in sec9.splitlines():
    m = re.match(r'^\*\*([ABC])\. ', line)
    if m: cur = m.group(1); continue
    if line.startswith('| ') and not line.startswith(('| Quantity', '|---')):
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) >= 7 and re.match(r'^[A-Za-z_0-9.]+:\d+$', c[5]): (rowsC if cur == 'C' else rowsAB).append((cur, c))
with open('rows_118.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['part', 'quantity', 'recorded', 'reproduced', 'abs_table', 'rel_table', 'source', 'outcome_table', 'source_line_holds_recorded', 'reproduced_in_4thread_key', 'abs_mine', 'rel_mine', 'tolerance', 'within_tolerance'])
    for g, c in rowsAB:
        q, rv, pv, ab, rl, spec, out = c[:7]; r = float(rv); p = float(pv)
        nums = [float(x) for x in NUM.findall(line_of(srcdir, spec))]
        ad = abs(r - p); rd = ad / abs(r) if r != 0 else 0.0; tol = 1e-6 if 'mean' in q else (1e-7 if 'order' in q else 1e-9)
        w.writerow([g, q, rv, pv, ab, rl, spec, out, r in nums, ';'.join(fourkeys.get(p, [])), f"{ad:.3g}", f"{rd:.3g}", tol, rd <= tol])
with open('rows_20.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['quantity', 'printed', 'full', 'abs_table', 'rel_table', 'source', 'outcome_table', 'printed_value_on_source_line_parsed', 'full_in_outputs', 'full_rounds_to_printed'])
    for g, c in rowsC:
        q, printed, fullv, ab, rl, spec, out = c[:7]; full = float(fullv)
        nums = [float(x) for x in NUM.findall(line_of(rulesdir, spec))]
        d = Decimal(printed); exp = d.as_tuple().exponent
        if 'e' in printed.lower(): sig = len(d.as_tuple().digits); rounds = float(f"{{:.{sig-1}e}}".format(full)) == float(printed)
        else: rounds = float(f"{full:.{max(-exp,0)}f}") == float(printed)
        w.writerow([q, printed, fullv, ab, rl, spec, out, float(printed) in nums, full in allvals, rounds])
print("rows_118.csv:", len(rowsAB), "rows_20.csv:", len(rowsC))
