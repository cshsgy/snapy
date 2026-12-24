"""Group C of the record's section 9: 20 rounded copies in the ruled documents. For each row (Quantity | Rounded | Full | Abs | Rel | DOC:line | Outcome):
(a) the cited document line contains the rounded value exactly as printed, (b) the full-precision value occurs as a leaf of the four-thread output
or of the source JSON files, (c) rounding the full value to the printed digits gives the rounded value. Usage: python3 -I check20.py <record.md> <docdir> <4thread.json> <srcdir>"""
import sys, re, json, glob, os
from decimal import Decimal
rec, docdir, four, srcdir = sys.argv[1:5]
def flat(o, pre=''):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items(): out.update(flat(v, f"{pre}/{k}" if pre else str(k)))
    elif isinstance(o, list):
        for i, v in enumerate(o): out.update(flat(v, f"{pre}[{i}]"))
    elif isinstance(o, bool): pass
    elif isinstance(o, (int, float)): out[pre] = float(o)
    return out
vals = set(flat(json.load(open(four))).values())
for f in glob.glob(os.path.join(srcdir, '*.json')): vals |= set(flat(json.load(open(f))).values())
text = open(rec).read(); secC = text[text.index('**C. '):]
rows = []
for line in secC.splitlines():
    if line.startswith('| ') and not line.startswith(('| Quantity', '|---')):
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) >= 7 and re.match(r'^[A-Za-z_0-9.]+:\d+$', c[5]): rows.append(c)
docs = {}
def doc_line(spec):
    f, n = spec.split(':'); n = int(n)
    if f not in docs: docs[f] = open(os.path.join(docdir, f)).read().splitlines()
    return docs[f][n - 1] if n - 1 < len(docs[f]) else ''
def rounds_to(full, printed):
    d = Decimal(printed); exp = d.as_tuple().exponent
    if 'e' in printed.lower():   # scientific: compare at the printed number of significant digits
        sig = len(d.as_tuple().digits); fmt = f"{{:.{sig-1}e}}"
        return float(fmt.format(full)) == float(printed)
    return round(full, -exp if exp < 0 else 0) == float(printed) or float(f"{full:.{max(-exp,0)}f}") == float(printed)
ok = [0, 0, 0]; bad = []
for c in rows:
    q, printed, fullv, ab, rl, spec, out = c[:7]; full = float(fullv)
    line = doc_line(spec)
    a = re.search(r'(?<![\d.])' + re.escape(printed) + r'(?![\d])', line) is not None
    b = full in vals
    cc = rounds_to(full, printed)
    ok[0] += a; ok[1] += b; ok[2] += cc
    if not (a and b and cc): bad.append((q, printed, fullv, spec, a, b, cc, line[:160]))
print(f"group C rows: {len(rows)} | printed value on the cited document line: {ok[0]}/{len(rows)} | full value present in the outputs: {ok[1]}/{len(rows)} | full rounds to printed: {ok[2]}/{len(rows)}")
for x in bad: print("  MISMATCH", x)
