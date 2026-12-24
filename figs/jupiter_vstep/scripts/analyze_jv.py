"""Per arm: step size, binding term and cost per simulated day from runs/<arm>/run.log (jvstep driver = stage1_x1 driver on main).
DIAG lines: cycle t dt bound=<x1|x2|x3|settle> ... dt_x1= dt_x2= dt_x3= dt_settle= retries=; MAXU lines: maxu1 maxvh dt dt_adv1; REDO/STOP/ABORT; WALL/SUMMARY.
Usage: python3 -I analyze_jv.py runs arm1 arm2 ..."""
import sys, os, re, json, statistics as st
root = sys.argv[1]
def num(line, key):
    m = re.search(key + r'=(\S+)', line); return float(m.group(1)) if m else None
print("arm | steps | retries | dt median (min-max) s | binding term counts | dt_x1 / dt_x2 / dt_x3 / dt_settle medians | max|u1| end | s wall per simday | end t (simday) | notes")
for arm in sys.argv[2:]:
    p = os.path.join(root, arm, 'run.log')
    if not os.path.exists(p): print(f"{arm} | (no log)"); continue
    L = open(p, errors='replace').read().splitlines()
    diag = [l for l in L if l.startswith('DIAG ')]; maxu = [l for l in L if l.startswith('MAXU ')]
    redo = [l for l in L if l.startswith('REDO ')]; stop = [l for l in L if l.startswith(('STOP', 'ABORT'))]
    summ = [l for l in L if l.startswith('SUMMARY')]; wall = [l for l in L if l.startswith('WALL ')]
    if not diag: print(f"{arm} | no DIAG lines; tail: {' / '.join(L[-3:])[:200]}"); continue
    dts = [num(l, 'dt') for l in diag]; bounds = {}
    for l in diag:
        b = re.search(r'bound=(\w+)', l).group(1); bounds[b] = bounds.get(b, 0) + 1
    med = lambda k: st.median([num(l, k) for l in diag if num(l, k) is not None and num(l, k) < 1e30] or [float('nan')])
    u1 = num(maxu[-1], 'maxu1') if maxu else float('nan')
    tend = num(diag[-1], 't'); steps = len(diag)
    spd = None
    if summ:
        m = re.search(r'wall_per_simday=(\S+)', summ[-1]) or re.search(r'simday=(\S+)', summ[-1]); spd = m.group(1) if m else summ[-1][:120]
    elif wall: spd = re.search(r'wall_per_simday=(\S+)', wall[-1]).group(1) + ' (last WALL line)'
    notes = (f"{len(redo)} REDO" if redo else "no REDO") + (("; " + stop[-1][:80]) if stop else "")
    print(f"{arm} | {steps} | {len(redo)} | {st.median(dts):.0f} ({min(dts):.0f}-{max(dts):.0f}) | {bounds} | {med('dt_x1'):.0f} / {med('dt_x2'):.0f} / {med('dt_x3'):.0f} / {med('dt_settle'):.0f} | {u1:.2f} | {spd} | {tend/86400:.2f} | {notes}")
    if summ: print("    " + summ[-1][:220])
