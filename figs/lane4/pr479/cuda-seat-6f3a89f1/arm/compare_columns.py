"""Compare the end states of the three columns: FP32@main, FP32@head, FP64@main. Reports max |diff| of scalar_s, hydro_w rho/p/T-proxy between columns."""
import sys, torch, json
cols = {n: torch.load(f"{d}/state_end.pt", map_location="cpu", weights_only=True) for n, d in (x.split("=") for x in sys.argv[1:])}
def interior(t, ng=3): return t[..., ng:-ng, ng:-ng].double()
names = list(cols)
print("| pair | max|Δ scalar_s| | max|Δ rho|/rho | max|Δ p|/p | max|Δ v1| m/s |"); print("|---|---|---|---|---|")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        A, B = cols[names[i]], cols[names[j]]
        ds = (interior(A["scalar_s"]) - interior(B["scalar_s"])).abs().max().item()
        wa, wb = interior(A["hydro_w"]), interior(B["hydro_w"])
        print(f"| {names[i]} vs {names[j]} | {ds:.3e} | {((wa[0]-wb[0]).abs()/wa[0]).max().item():.3e} | {((wa[4]-wb[4]).abs()/wa[4]).max().item():.3e} | {(wa[1]-wb[1]).abs().max().item():.3e} |")
for n in names:
    s = json.load(open(f"{dict(x.split('=') for x in sys.argv[1:])[n]}/summary.json")); print(f"{n}: neg {s['negative_cell_stages']}, smin {s['smin']:.3e}, rejected {s['rejected_steps']}, amount drift {s['amount_rel_drift']:.3e}, register {s['tracer_register']}, hydro_u {s['hydro_u_dtype']}")
