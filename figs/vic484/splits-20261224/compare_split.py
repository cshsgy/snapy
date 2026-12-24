"""412 s vs 550 s step-1 split (offset back in the energy column): per stage and level, the explicit and the solve part and the stage change, with the 550/412 ratio next to dt ratio 1.335."""
import re, sys
def parse(f):
    d = {}; stage = None
    for line in open(f):
        m = re.match(r"### stage (\d)", line)
        if m: stage = int(m.group(1)); continue
        if line.startswith("### whole"): stage = "step"; continue
        m = re.match(r"\| (\d+) \| ([\w ]+) \| ([^|]+)\| ([^|]+)\| ([^|]+)\|", line)
        if m and stage is not None:
            vals = [float(x) for x in m.groups()[2:5]]
            d[(stage, int(m.group(1)), m.group(2).strip())] = vals
    return d
a, b = parse(sys.argv[1]), parse(sys.argv[2]); R = 550 / 412
def ratio(x, y): return "n/a" if x == 0 else f"{y / x:.3f}"
for stage in (0, 1, 2):
    print(f"\n### stage {stage}: explicit (W*du0 [+offset]) | solve (W*corr) | stage change; 412 s -> 550 s, ratio (dt ratio 1.335)")
    print("| level | row | explicit 412 | explicit 550 | ratio | solve 412 | solve 550 | ratio | change 412 | change 550 | ratio |"); print("|---|---|---|---|---|---|---|---|---|---|---|")
    for L in (55, 56, 57, 58, 59, 60):
        for row in ("density", "x1 momentum", "energy"):
            x, y = a[(stage, L, row)], b[(stage, L, row)]
            print(f"| {L} | {row} | {x[0]:+.4e} | {y[0]:+.4e} | {ratio(x[0], y[0])} | {x[1]:+.4e} | {y[1]:+.4e} | {ratio(x[1], y[1])} | {x[2]:+.4e} | {y[2]:+.4e} | {ratio(x[2], y[2])} |")
print("\n### whole step change (end - start)")
print("| level | row | 412 s | 550 s | ratio |"); print("|---|---|---|---|---|")
for L in (55, 56, 57, 58, 59, 60):
    for row in ("density", "x1 momentum", "energy"):
        x, y = a[("step", L, row)], b[("step", L, row)]
        print(f"| {L} | {row} | {x[2]:+.4e} | {y[2]:+.4e} | {ratio(x[2], y[2])} |")
