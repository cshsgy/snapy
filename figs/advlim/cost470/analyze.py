import json, csv, glob, os, statistics as st
E = os.path.dirname(os.path.abspath(__file__))
cases = ["main_ctl", "main_filt15", "fix_filt15", "p450_ctl", "p450_filt15", "fixon450_filt15"]
res = {}
for c in cases:
    rows = []
    for rep in (1, 2, 3):
        d = f"{E}/runs/{c}_r{rep}"
        s = json.load(open(f"{d}/summary.json"))
        st_rows = list(csv.DictReader(open(f"{d}/steps.csv")))
        w5 = float(st_rows[4]["wall"]); wl = float(st_rows[-1]["wall"]); n5 = int(st_rows[4]["cycle"]); nl = int(st_rows[-1]["cycle"])
        tps = (wl - w5) / (nl - n5)
        rows.append(dict(steps=s["steps"], retries=s["retries"], wall=s["wall_seconds"], wpd=s["wall_per_model_day"], dt0=s["dt0"], tps=tps, nlog=len(st_rows)))
    res[c] = rows
def rng(v): return f"{st.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})"
print(f"{'case':18s} {'steps':>6s} {'retries':>7s} {'time/step s (min-max)':>26s} {'wall/day s (min-max)':>26s} dt0")
for c in cases:
    r = res[c]
    print(f"{c:18s} {r[0]['steps']:6d} {max(x['retries'] for x in r):7d} {rng([x['tps'] for x in r]):>26s} {rng([x['wpd'] for x in r]):>26s} {r[0]['dt0']:.1f}")
m = {c: (st.mean([x['tps'] for x in res[c]]), st.mean([x['wpd'] for x in res[c]])) for c in cases}
print("\nratios (time/step, wall/day):")
print(f"  fix / main, filter cfl 1.5:        {m['fix_filt15'][0]/m['main_filt15'][0]:.3f}  {m['fix_filt15'][1]/m['main_filt15'][1]:.3f}")
print(f"  fix-on-#450 / #450, filter 1.5:    {m['fixon450_filt15'][0]/m['p450_filt15'][0]:.3f}  {m['fixon450_filt15'][1]/m['p450_filt15'][1]:.3f}")
print(f"  #450 / main, control:              {m['p450_ctl'][0]/m['main_ctl'][0]:.3f}  {m['p450_ctl'][1]/m['main_ctl'][1]:.3f}")
print(f"  #450 / main, filter:               {m['p450_filt15'][0]/m['main_filt15'][0]:.3f}  {m['p450_filt15'][1]/m['main_filt15'][1]:.3f}")
print("filter gain (ctl wall/day over filt wall/day):")
print(f"  main:            {m['main_ctl'][1]/m['main_filt15'][1]:.2f}x")
print(f"  main -> fix:     {m['main_ctl'][1]/m['fix_filt15'][1]:.2f}x")
print(f"  #450:            {m['p450_ctl'][1]/m['p450_filt15'][1]:.2f}x")
print(f"  #450 -> fix:     {m['p450_ctl'][1]/m['fixon450_filt15'][1]:.2f}x")
json.dump(res, open(f"{E}/results.json", "w"), indent=1)
