"""Independent 490-value comparison: flatten each scorer-output JSON to named numeric leaves, compare the 22 December file (original grid)
with the regenerated one-thread and the four-thread substitute-grid outputs. Keys only in the newer files (verdict/flag fields) are ignored,
as the record's section 3 says. Usage: python3 -I compare490.py <22dec.json> <1thread.json> <4thread.json>"""
import sys, json, math
def flat(o, pre=''):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items(): out.update(flat(v, f"{pre}/{k}" if pre else str(k)))
    elif isinstance(o, list):
        for i, v in enumerate(o): out.update(flat(v, f"{pre}[{i}]"))
    elif isinstance(o, bool): pass
    elif isinstance(o, (int, float)): out[pre] = float(o)
    return out
ref, one, four = (flat(json.load(open(p))) for p in sys.argv[1:4])
print(f"numeric leaves: 22Dec {len(ref)} | 1-thread {len(one)} | 4-thread {len(four)}")
for tag, other in (('1-thread', one), ('4-thread', four)):
    missing = [k for k in ref if k not in other]; extra = len([k for k in other if k not in ref])
    eq = diff = 0; rows = []
    for k, a in ref.items():
        if k not in other: continue
        b = other[k]
        if a == b or (math.isnan(a) and math.isnan(b)): eq += 1
        else:
            diff += 1; ad = abs(a - b); rd = ad / abs(a) if a != 0 else float('inf'); rows.append((k, a, b, ad, rd))
    print(f"{tag}: compared {eq+diff} | equal {eq} | different {diff} | 22Dec keys missing in it {len(missing)} | extra keys ignored {extra}")
    for k, a, b, ad, rd in sorted(rows, key=lambda r: -r[3]): print(f"   {k} | {a!r} | {b!r} | abs {ad:.1e} | rel {rd:.1e}")
    if rows: print(f"   max abs {max(r[3] for r in rows):.1e} | max rel {max(r[4] for r in rows):.1e} | all C96-related: {all(('C96' in r[0]) for r in rows)}")
