"""swap_stages.py: Xi's input swap (1798152613): from the saved step-20 state run stage 0 with dt_a, then stages 1 and 2 with dt_b, and
print column (b,k,j) density / x1 momentum / energy at levels 55-60 after each stage plus the stage net changes (minus the RK average).
python swap_stages.py --deck D --load S --dt0 412 --dt12 550 --col 2,9,43 --out DIR"""
import argparse, os, tempfile, torch, yaml, snapy
ap = argparse.ArgumentParser(); ap.add_argument("--deck", required=True); ap.add_argument("--load", required=True); ap.add_argument("--dt0", type=float, required=True)
ap.add_argument("--dt12", type=float, required=True); ap.add_argument("--col", default="2,9,43"); ap.add_argument("--out", required=True); ap.add_argument("--cycle", type=int, default=121)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); b, k, j = [int(x) for x in a.col.split(",")]; g = 3
cfg = yaml.safe_load(open(a.deck)); device = torch.device("cuda", 0)
with tempfile.NamedTemporaryFile("w", suffix=".yaml") as deck:
    yaml.safe_dump(cfg, deck); deck.flush(); opts = snapy.MeshOptions.from_yaml(deck.name); opts.blocks_per_process(int(cfg["distribute"].get("blocks_per_process", 6))); mesh = snapy.Mesh(opts)
raw = torch.load(a.load, map_location="cpu", weights_only=True); states = []
for rank, block in enumerate(mesh.blocks):
    block.to(device); states.append({"hydro_w": raw[rank]["hydro_w"].to(device=device, dtype=torch.float64).contiguous()})
states, _ = mesh.initialize(states); mesh.set_cycle(a.cycle)
def col(): return states[b]["hydro_u"].double()[:, g + k, g + j, g:g + 100].detach().cpu().clone()
us = [col()]; dts = [a.dt0, a.dt12, a.dt12]; W = [1.0, 0.25, 2 / 3]
for s in range(3):
    mesh.forward(states, dts[s], s); torch.cuda.synchronize(); us.append(col())
redo = int(mesh.check_redo(states))
print(f"swap dt0={a.dt0:g} dt12={a.dt12:g} column ({b},{k},{j}) redo={redo}")
rows = {"density": 0, "x1 momentum": 1, "energy": 4}
for s in range(3):
    print(f"\n### stage {s} (dt {dts[s]:g}): net change minus the RK average, levels 55-60")
    print("| level | density | x1 momentum | energy |"); print("|---|---|---|---|")
    for L in range(55, 61):
        vals = []
        for name, r in rows.items():
            ch = float(us[s + 1][r, L] - us[s][r, L]) - (0.0 if s == 0 else (0.75 if s == 1 else 1 / 3) * float(us[0][r, L] - us[s][r, L])); vals.append(ch)
        print(f"| {L} | {vals[0]:+.5e} | {vals[1]:+.5e} | {vals[2]:+.5e} |")
print("\n### whole step (end - start)"); print("| level | density | x1 momentum | energy |"); print("|---|---|---|---|")
for L in range(55, 61): print(f"| {L} | " + " | ".join(f"{float(us[3][r, L] - us[0][r, L]):+.5e}" for r in rows.values()) + " |")
torch.save(us, os.path.join(a.out, "column_states.pt"))
