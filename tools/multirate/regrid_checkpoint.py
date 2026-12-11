#!/usr/bin/env python3
"""Regrid a lane-b panel checkpoint (panel-N.pt: torch::save({hydro_u with ghosts,
[t, cycle]})) from one ghost width to another. The interior and the ghost rows both
widths have are copied bitwise; a wider target's new outer rows copy their inner
neighbour (the first exchange and the boundary fill of every stage overwrite every
ghost row before it is read); a narrower target drops the outer rows. A dimension
whose extent is not nx + 2 nghost_in for the deck's nx (a single-cell direction) is
left alone.

  python regrid_checkpoint.py --deck deck.yaml --in CK3 --out CK4 --nghost-out 4
  python regrid_checkpoint.py --deck deck.yaml --compare CK_A CK_B [--nghost-b 4]
      (interiors bitwise? the ghost widths of A and B from --nghost-in / --nghost-b)
"""
import argparse, glob, os, re, sys
import torch, yaml


def load_panel(path):
    m = torch.jit.load(path, map_location="cpu")
    ts = list(m.parameters()) + list(m.buffers())
    if len(ts) != 2:
        ts = [getattr(m, n) for n in ("0", "1")]
    return ts[0].double(), ts[1].double()


class _Pair(torch.nn.Module):
    def __init__(self, u, meta):
        super().__init__()
        self.register_buffer("0", u)
        self.register_buffer("1", meta)

    def forward(self):
        return getattr(self, "0")


def save_panel(path, u, meta):
    torch.jit.script(_Pair(u.detach().cpu().double().contiguous(), meta.detach().cpu().double())).save(path)


def cells_of(deck):
    with open(deck) as f:
        c = yaml.safe_load(f)["geometry"]["cells"]
    return int(c["nx1"]), int(c["nx2"]), int(c["nx3"]), int(c.get("nghost", 3))


def regrid(u, nx, ng_in, ng_out, pad="copy"):
    """u: (rows, x3, x2, x1) with ng_in ghost rows on the padded dims; pad "copy"
    fills a wider target's new outer rows with their inner neighbour, "nan" with
    NaN (a check that every ghost row is refilled before it is read)"""
    out = u
    for dim, n in ((1, nx[2]), (2, nx[1]), (3, nx[0])):
        if u.size(dim) != n + 2 * ng_in:
            continue
        if ng_out >= ng_in:
            extra = ng_out - ng_in
            first = out.narrow(dim, 0, 1).expand(*[extra if d == dim else out.size(d) for d in range(out.dim())])
            last = out.narrow(dim, out.size(dim) - 1, 1).expand(*[extra if d == dim else out.size(d) for d in range(out.dim())])
            if pad == "nan":
                first, last = torch.full_like(first, float("nan")), torch.full_like(last, float("nan"))
            out = torch.cat([first, out, last], dim) if extra else out
        else:
            out = out.narrow(dim, ng_in - ng_out, n + 2 * ng_out)
    return out.contiguous()


def interior(u, nx, ng):
    for dim, n in ((1, nx[2]), (2, nx[1]), (3, nx[0])):
        if u.size(dim) == n + 2 * ng:
            u = u.narrow(dim, ng, n)
    return u


def panels(d):
    return sorted(glob.glob(os.path.join(d, "panel-*.pt")), key=lambda p: int(re.search(r"panel-(\d+)", p).group(1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", required=True, help="the deck of the checkpoint (nx1/nx2/nx3)")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out")
    ap.add_argument("--nghost-in", type=int, help="ghost rows of the input (default: the deck's)")
    ap.add_argument("--nghost-out", type=int, default=4)
    ap.add_argument("--pad", choices=("copy", "nan"), default="copy",
                    help="fill of the new outer ghost rows: the inner neighbour, or NaN as a refill check")
    ap.add_argument("--compare", nargs=2, metavar=("CK_A", "CK_B"))
    ap.add_argument("--nghost-b", type=int, default=4, help="ghost rows of CK_B in --compare")
    a = ap.parse_args()
    nx1, nx2, nx3, ng_deck = cells_of(a.deck)
    nx = (nx1, nx2, nx3)
    ng_in = a.nghost_in or ng_deck
    if a.compare:
        ok = True
        for pa, pb in zip(panels(a.compare[0]), panels(a.compare[1])):
            ua, ma = load_panel(pa)
            ub, mb = load_panel(pb)
            ia, ib = interior(ua, nx, ng_in), interior(ub, nx, a.nghost_b)
            same = ia.shape == ib.shape and bool(torch.equal(ia, ib))
            diff = float((ia - ib).abs().max()) if ia.shape == ib.shape else float("nan")
            print(f"{os.path.basename(pa)}: interior {'bitwise' if same else 'DIFFERENT'} max|diff| {diff:.3e} "
                  f"t {float(ma[0]):.6g}/{float(mb[0]):.6g} cycle {int(ma[1])}/{int(mb[1])}")
            ok = ok and same and bool(torch.equal(ma, mb))
        print("COMPARE", "SAME" if ok else "DIFFERENT")
        return 0 if ok else 1
    if not (a.inp and a.out):
        sys.exit("--in and --out, or --compare")
    os.makedirs(a.out, exist_ok=True)
    for p in panels(a.inp):
        u, meta = load_panel(p)
        v = regrid(u, nx, ng_in, a.nghost_out, a.pad)
        assert torch.equal(interior(u, nx, ng_in), interior(v, nx, a.nghost_out))
        save_panel(os.path.join(a.out, os.path.basename(p)), v, meta)
        print(f"{os.path.basename(p)}: {tuple(u.shape)} -> {tuple(v.shape)} (nghost {ng_in} -> {a.nghost_out}), "
              f"t {float(meta[0]):.6g} cycle {int(meta[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
