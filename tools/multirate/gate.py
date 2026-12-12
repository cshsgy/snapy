#!/usr/bin/env python3
"""Gate harness for the horizontal multirate step (design delta r3, section 7,
runs (iv) and (iv-b); the per-rank counter identities of the step-2 rulings).

One arm per invocation on a cubed-sphere deck: the multirate arm (--substeps
n at the big step rho x the deck's acoustic step) or the control arm (the
deck's own rk3s4 step at its cfl). Both run through the StageExecutor with
the deck's execution mode (strict cuda-graph for the gate). Every accepted
step records, per rank, into <out>/rank-<rank>.json and on rank 0 as one
record line:

  growth_norm   per conservative row r, N_r = max over the four stages of
                [max over ranks of max interior |delta_r| at the stage end]
                / [max over ranks of max interior |U_r| at the stage start],
                delta the multirate arm's perturbation from the stage's
                forcing state (multirate.e), both maxima allreduced before
                the division; a row whose reference maximum is 0 is skipped
  report        Mesh.execution_report() after the step and its deltas from
                the previous step: step 1 captures = graphs = replays > 0;
                later d_replays = graphs x attempts, d_eager = 0, d_host = the
                scheduled host segments x attempts (0 on the Mesh path), captures and cuts
                constant except on a step with re-captures, which are listed
                (execution_recaptures, one line each)
  clips         the EOS limiter's floor mark (an interior density or energy
                floored) and NaN mark, the check_redo flag, and finiteness;
                on a redo the step is retried at a halved dt from the saved
                state (up to --max-attempts), the attempts and the time spent
                in redone attempts are recorded, every attempt is in the arm's
                cost (S stays end to end), and a retry on the multirate arm
                makes the run "growing" (Xi 1796713600, 1796713662)
  wall          the step's wall time after a device synchronisation, and
                forward_wall, the four forward calls alone (each synchronised);
                the harness's own diagnostics (norms, counters, clip
                accounting) sit outside forward_wall, and S is read from it
                (Xi 1796712423); the whole-step reading is kept beside it

The growth rule (iv-b): over the run, with the baseline after --baseline-step
steps, any row's norm at the end above twice its baseline, any floor mark,
any redo flag or a non-finite state is "growing"; the identities are checked
separately and a violation invalidates the run rather than counting as growth.

Multi-rank: run under torchrun with the deck's blocks_per_process 1 and
WORLD_SIZE 6 (one panel per rank); the harness opens its own gloo group on
MASTER_PORT + 1 for the two allreduces. Single process: blocks_per_process 6.
On a one-GPU host launch the ranks as plain python processes with RANK,
LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and a free MASTER_PORT set by hand (the
layout's process group rendezvous reads MASTER_PORT, which torchrun's agent
store already holds) and --cuda-device 0, or --device cpu --execution eager
--no-strict for a bitwise check against the single process.

  python gate.py --deck deck.yaml --out DIR [--checkpoint DIR | --init isothermal]
                 [--substeps N --rho 3.0 | --control] [--steps 1136]
                 [--execution cuda-graph|eager] [--no-strict]
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import torch
import yaml

ROWS = ("rho", "m1", "m2", "m3", "E")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def rank_env():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", str(rank)))
    return rank, world, local


def patched_deck(path, args):
    with open(path) as f:
        d = yaml.safe_load(f)
    intg = d.setdefault("integration", {})
    intg["type"] = "rk3s4"
    intg["execution"] = args.execution
    intg["execution-strict"] = not args.no_strict
    intg["nlim"] = -1
    intg["tlim"] = 1.0e30
    if args.control:
        intg.pop("multirate", None)
    else:
        intg["multirate"] = {"substeps": args.substeps,
                             "seam-correction": not args.no_seam_correction}
        if args.fast_operator:  # fb: the split-explicit centred operator (item 3)
            intg["multirate"]["fast-operator"] = args.fast_operator
        if args.fast_vertical:  # the vertical (m1, p') column update inside every substep
            intg["multirate"]["vertical"] = True
    if args.implicit_scheme is not None:
        intg["implicit-scheme"] = args.implicit_scheme
    if args.blocks_per_process is not None:
        d.setdefault("distribute", {})["blocks_per_process"] = args.blocks_per_process
    d.pop("outputs", None)
    return d


def interior(blk, t):
    c = blk.module("coord")
    return t[..., c.kl():c.ku() + 1, c.jl():c.ju() + 1, c.il():c.iu() + 1]


def panel_of(blk, index=0):
    """the block's panel: its rank's third loc_of entry; the rank from the
    layout options when bound, else RANK x blocks_per_process + index"""
    layout = blk.get_layout()
    opts = layout.options
    try:
        r = opts.rank()
    except AttributeError:
        rank, _, _ = rank_env()
        r = rank * int(os.environ.get("SNAPY_BLOCKS_PER_PROCESS", "1")) + index
    return layout.loc_of(r)[2]


def eos_of(blk):
    for _, m in blk.named_modules():
        if type(m).__name__ in ("IdealMoist", "IdealGas", "MoistMixture"):
            return m
    raise RuntimeError("no EOS module on the block")


def load_checkpoint(path, blk, index=0):
    """the lane-b panel checkpoint: torch::save({hydro_u (cpu), [t, cycle]})"""
    m = torch.jit.load(os.path.join(path, f"panel-{panel_of(blk, index)}.pt"), map_location="cpu")
    ts = list(m.parameters()) + list(m.buffers())
    if len(ts) != 2:
        # torch::save of a vector stores the tensors as attributes
        ts = [getattr(m, n) for n in ("0", "1")]
    u, meta = ts[0].double(), ts[1].double()
    return u, float(meta[0]), int(meta[1])


def isothermal_state(blk, w, panel, smooth=False, rd=287.0, t0=280.0, p0=1.0e5, grav=9.8, wind=0.0):
    """a hydrostatic isothermal column at rest; "isothermal": a 1e-3 random
    density perturbation keyed by the panel (cell-wise noise); "smooth": a
    smooth warm anomaly (1 K Gaussian in longitude and latitude, panel 0
    only). Smoke-test states, not the gate's developed checkpoint. rd, t0,
    p0 and the gravity (positive, downward) default to the gate deck's
    air-like column; --init-rd/--init-t0/--init-p0 and the deck's grav1
    give a deep ice-giant-like column (the tall-column test of ADI thread
    1797060383)"""
    from snapy import kIDN, kIPR, kIV1, kIV2, kIV3
    bufs = dict(blk.named_buffers())
    x1v = bufs["coord.x1v"].double()
    z = (x1v - float(x1v[blk.module("coord").il()])).view(1, 1, -1)
    if smooth:
        x2v, x3v = bufs["coord.x2v"].double().cpu(), bufs["coord.x3v"].double().cpu()
        X3, X2 = torch.meshgrid(x3v, x2v, indexing="ij")
        bump = 1.0e-3 * torch.exp(-((X2 / 0.3) ** 2 + (X3 / 0.3) ** 2) / 2.)
        pert = -(bump if panel == 0 else torch.zeros_like(bump)).unsqueeze(-1)
    else:
        g = torch.Generator().manual_seed(1234 + panel)
        pert = 1.0e-3 * (torch.rand(w.shape[1:], generator=g, dtype=torch.float64) - 0.5)
    p = p0 * torch.exp(-grav * z / (rd * t0))
    w[kIPR] = p.expand_as(w[kIPR])
    w[kIDN] = (p / (rd * t0)).expand_as(w[kIDN]) * (1. + pert.to(w.device))
    w[kIV1] = 0.
    w[kIV2] = 0.
    w[kIV3] = 0.
    if wind:
        # a solid-body zonal wind u = wind x cos(lat) (contravariant panel components, as
        # examples/jw06.py): the D1b-like jet of the tall-column test (ADI thread 1797060383)
        import snapy
        beta, alpha = torch.meshgrid(bufs["coord.x3v"].double(), bufs["coord.x2v"].double(), indexing="ij")
        lon, lat = snapy.coord.cs_ab_to_lonlat(snapy.coord.get_cs_face_name(panel), alpha, beta)
        east = torch.zeros((3, *alpha.shape), dtype=alpha.dtype, device=alpha.device)
        east[2].fill_(1.)
        snapy.coord.cs_sph_to_contra_(east, alpha, beta, panel)
        w[kIV1:kIV3 + 1] = (east * (wind * torch.cos(lat)))[..., None].to(w.device)
    if w.shape[0] > 5:
        w[5:] = 0.


def clamp_hits(blocks, mv, starts, stage):
    """after a stage, per block: the VIC dry-gas clamp's cells of that stage
    (mass_corr[IPR] > 0, zeroed per solve), the dry density the stage left
    there and the stage increment per row at those cells (for --redo-diag;
    the state is rolled back by check_redo, so this is read here)"""
    from snapy import kIDN, kIPR, kICY
    out = []
    for blk, v, u0 in zip(blocks, mv, starts):
        bufs = dict(blk.named_buffers())
        mc = bufs.get("hydro.icorr.mass_corr")
        rec = {"stage": stage, "n": 0}
        if mc is not None and mc.numel() and mc.shape[0] > kIPR:
            m = mc.double()
            if tuple(m.shape[1:]) == tuple(v["hydro_u"].shape[1:]):
                m = interior(blk, m)
            u = interior(blk, v["hydro_u"]).double()
            if tuple(m.shape[1:]) == tuple(u.shape[1:]):
                hit = m[kIPR] > 0.
                n = int(hit.sum())
                rec["n"] = n
                if n:
                    u0i = interior(blk, u0).double()
                    ref = u0i.abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
                    dry = u[kIDN] - (u[kICY:].sum(0) if u.shape[0] > kICY else 0.)
                    dry0 = u0i[kIDN] - (u0i[kICY:].sum(0) if u0i.shape[0] > kICY else 0.)
                    rec.update({"columns": int(hit.any(dim=-1).sum()),
                                "levels": [int(x) for x in torch.nonzero(hit.flatten(0, 1).any(dim=0)).flatten().tolist()],
                                "dry_min_after": float(dry[hit].min()), "dry_min_before": float(dry0[hit].min()),
                                "corr_max": float(m[kIDN][hit].abs().max()),
                                "inc": [float((u - u0i)[r][hit].abs().max() / ref[r]) for r in range(u.shape[0])]})
                    # the parts of the stage at those cells, per row, on the same scale: the
                    # explicit tendency before the implicit solve (icorr.du0), the implicit
                    # correction it added (icorr.corr), and the multirate fast state e
                    parts = {}
                    for key, name in (("hydro.icorr.du0", "du0"), ("hydro.icorr.corr", "corr")):
                        t = bufs.get(key)
                        if t is not None and t.numel() and t.shape[0] == u.shape[0]:
                            t = t.double()
                            if tuple(t.shape[1:]) == tuple(v["hydro_u"].shape[1:]):
                                t = interior(blk, t)
                            if tuple(t.shape[1:]) == tuple(u.shape[1:]):
                                parts[name] = [float(t[r][hit].abs().max() / ref[r]) for r in range(u.shape[0])]
                    try:
                        e = blk.state_storage("multirate.e")
                        if e is not None and e.numel() and e.shape[0] == u.shape[0]:
                            e = interior(blk, e.double())
                            if tuple(e.shape[1:]) == tuple(u.shape[1:]):
                                parts["fast_e"] = [float(e[r][hit].abs().max() / ref[r]) for r in range(u.shape[0])]
                    except Exception:
                        pass
                    rec["parts"] = parts
                    rec["hit"] = hit.cpu()  # the interior (k, j, i) mask, for the per-column print
            else:
                rec["shape"] = tuple(mc.shape)
        out.append(rec)
    return out


def clamp_columns(hit, ncols, margin=2):
    """the clamp cells of a stage by column (ADI thread 1797066326): per column (k, j)
    of the interior mask the count and the level range, the columns classed as corner
    (within margin cells of a panel corner in both directions), edge (one direction)
    or interior, and the ncols largest columns by count (0 = all)"""
    nc3, nc2 = hit.shape[0], hit.shape[1]
    cols = torch.nonzero(hit.any(dim=-1))
    rows = []
    for kk, jj in cols.tolist():
        lv = torch.nonzero(hit[kk, jj]).flatten()
        rows.append((int(hit[kk, jj].sum()), kk, jj, int(lv.min()), int(lv.max())))
    rows.sort(key=lambda r: (-r[0], r[1], r[2]))
    cls = {"corner": 0, "edge": 0, "interior": 0}
    for _, kk, jj, _, _ in rows:
        ek = kk < margin or kk >= nc3 - margin
        ej = jj < margin or jj >= nc2 - margin
        cls["corner" if ek and ej else "edge" if ek or ej else "interior"] += 1
    shown = rows if ncols <= 0 else rows[:ncols]
    txt = " ".join(f"({kk},{jj}):{n} i[{lo}-{hi}]" for n, kk, jj, lo, hi in shown)
    more = f" +{len(rows) - len(shown)} more" if len(rows) > len(shown) else ""
    return f"columns corner {cls['corner']} edge {cls['edge']} interior {cls['interior']} (margin {margin}); (k,j):cells i[lo-hi] {txt}{more}"


def redo_diag(blocks, mv, saved, stage_hits, k, attempt, dt, nrow, rank, limit_rows=6, ncols=8):
    """one line per block on a failed attempt (--redo-diag): the causes this
    block raised, and for the VIC dry-gas clamp the cells it emptied per
    stage (count, columns, levels, the dry density before/after, the
    increment per row there, and the per-column table of clamp_columns);
    the state itself is already rolled back"""
    from snapy import kIDN, kIPR
    for i, (blk, v) in enumerate(zip(blocks, mv)):
        bufs = dict(blk.named_buffers())
        eos = eos_of(blk)
        w = interior(blk, v["hydro_w"]).double()
        causes = []
        try:
            dfl, pfl = float(eos.options.density_floor()), float(eos.options.pressure_floor())
            nfd, nfp = int((w[kIDN] <= 1.001 * dfl).sum()), int((w[kIPR] <= 1.001 * pfl).sum())
        except Exception:
            nfd = nfp = -1
        if nfd > 0 or nfp > 0:
            causes.append(f"floor(rho {nfd}, p {nfp})")
        dcs = bufs.get("hydro.icorr.dry_clamp_step")
        if dcs is not None and dcs.numel() and float(dcs.flatten()[0]) > 0.:
            causes.append("clamp")
        if hasattr(eos, "limiter_marks"):
            mk = eos.limiter_marks()
            if mk is not None and mk.numel() >= 2:
                if int(mk[0]):
                    causes.append("limiter-patch")
                if int(mk[1]):
                    causes.append("limiter-nan")
        nnan = int((~torch.isfinite(v["hydro_u"])).sum())
        if nnan:
            causes.append(f"nan({nnan})")
        pos = [bufs.get(f"hydro.positivity_{n}") for n in ("hits", "severe", "min")]
        pos_txt = "pos hits/severe/min " + "/".join(f"{float(p.flatten()[0]):.3g}" if p is not None and p.numel() else "-" for p in pos)
        parts = []
        for hits in stage_hits:
            h = hits[i] if i < len(hits) else {"n": 0}
            if h.get("n"):
                inc = " ".join(f"{x:.2e}" for x in h["inc"][:limit_rows])
                extra = "".join(f", {name} [{' '.join(f'{x:.2e}' for x in vals[:limit_rows])}]"
                                for name, vals in h.get("parts", {}).items())
                coltxt = ("; " + clamp_columns(h["hit"], ncols)) if "hit" in h else ""
                parts.append(f"stage {h['stage']}: {h['n']} cells in {h['columns']} columns, levels {h['levels']}, "
                             f"dry rho min before/after {h['dry_min_before']:.3e}/{h['dry_min_after']:.3e}, "
                             f"max |dry mass corr| {h['corr_max']:.3e}, stage |du|/ref per row [{inc}]{extra}{coltxt}")
            elif "shape" in h:
                parts.append(f"stage {h['stage']}: mass_corr shape {h['shape']} not matched")
        clamp_txt = ("; clamp cells " + " | ".join(parts)) if parts else ""
        print(f"redo-diag rank {rank} block {i} panel {panel_of(blk, i)} step {k} attempt {attempt} dt {dt:.6g}: "
              f"causes [{', '.join(causes) or 'none local'}]{clamp_txt}; {pos_txt}", flush=True)


def cells_report(blocks, mv, starts, stage, masks, rank, label):
    """--diag-cells: at the given interior cells, per row: max |x| over the cells with the
    cell index (k, j, i, interior) for the stage increment, du0 (the explicit tendency into
    the implicit solve), corr (its correction) and the solve's net du0 + corr; signed values
    at the cell of max |corr| for rho and m1; fast e where the arm has it"""
    from snapy import kIDN, kIV1
    for i, (blk, v, u0) in enumerate(zip(blocks, mv, starts)):
        mask = masks.get(i)
        if mask is None:
            continue
        mask = mask.get(stage, None) if isinstance(mask, dict) else mask
        if mask is None or not bool(mask.any()):
            continue
        mask = mask.to(v["hydro_u"].device)
        bufs = dict(blk.named_buffers())
        u = interior(blk, v["hydro_u"]).double()
        u0i = interior(blk, u0).double()
        ref = u0i.abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
        parts = {"inc": u - u0i}
        for key, name in (("hydro.icorr.du0", "du0"), ("hydro.icorr.corr", "corr")):
            t = bufs.get(key)
            if t is not None and t.numel() and t.shape[0] == u.shape[0]:
                t = t.double()
                if tuple(t.shape[1:]) == tuple(v["hydro_u"].shape[1:]):
                    t = interior(blk, t)
                if tuple(t.shape[1:]) == tuple(u.shape[1:]):
                    parts[name] = t
        if "du0" in parts and "corr" in parts:
            parts["net"] = parts["du0"] + parts["corr"]
        try:
            e = blk.state_storage("multirate.e")
            if e is not None and e.numel() and e.shape[0] == u.shape[0]:
                e = interior(blk, e.double())
                if tuple(e.shape[1:]) == tuple(u.shape[1:]):
                    parts["fast_e"] = e
        except Exception:
            pass
        idx = torch.nonzero(mask)  # (n, 3): k, j, i interior
        out = []
        for r, rname in ((kIDN, "rho"), (kIV1, "m1")):
            cols = []
            for name in ("inc", "du0", "corr", "net", "fast_e"):
                if name not in parts:
                    continue
                vals = parts[name][r][mask]
                a = int(vals.abs().argmax())
                cols.append(f"{name} {float(vals[a]) / float(ref[r]):+.2e}@{tuple(int(x) for x in idx[a])}")
            if "corr" in parts:
                a = int(parts["corr"][r][mask].abs().argmax())
                at = tuple(int(x) for x in idx[a])
                signed = " ".join(f"{name} {float(parts[name][r][mask][a]) / float(ref[r]):+.2e}"
                                  for name in ("inc", "du0", "corr", "net") if name in parts)
                cols.append(f"at max|corr| {at}: {signed}")
            out.append(f"{rname}: " + "; ".join(cols))
        print(f"diag-cells {label} rank {rank} block {i} panel {panel_of(blk, i)} stage {stage}: {int(mask.sum())} cells; "
              + " | ".join(out), flush=True)


def fast_pp_report(blocks, mv, step_starts, w_ins, stage, masks, rank, label):
    """the fast deviation's pressure at the loop entry and at the loop end of this stage
    (ADI thread 1797051161, the reference-state check): after the stage forward,
    multirate.ybar is Ybar_s, the loop's forcing state; the loop started from e =
    u0 - Ybar_s (u0 the step start) and ended at e = Y_s - Ybar_s (Y_s the stage
    output). For each, p'/p under the operator's own law p' = gm1 E' (gm1 =
    multirate.gm1, the frozen step value) and under the eint law p' = gm1 (eint(Y) -
    eint(Ybar)) of the du0-split records, max |.| over the interior with its cell,
    p the stage input's pressure; the clamp cell = the cell of max dry mass
    correction (mass_corr[IPR]) in the stage's mask, or of the whole interior."""
    from snapy import kIDN, kIV1, kIV2, kIV3, kIPR

    def has(t):
        return t is not None and t.numel() > 0

    for i, (blk, v, u0) in enumerate(zip(blocks, mv, step_starts)):
        try:
            yb = blk.state_storage("multirate.ybar").double()
            gm1 = blk.state_storage("multirate.gm1").double()
        except Exception:
            continue
        coord = blk.module("coord")
        il, iu = coord.il(), coord.iu()
        Y = v["hydro_u"].double()
        if gm1.shape[-1] != Y.shape[-1]:
            g = torch.zeros(Y.shape[1:], dtype=torch.float64, device=Y.device)
            g[..., il:iu + 1] = gm1
            g[..., :il] = g[..., il:il + 1]
            g[..., iu + 1:] = g[..., iu:iu + 1]
            gm1 = g
        p = interior(blk, w_ins[i].double()[kIPR]).abs().clamp_min(1e-300)

        def eint(u):
            return u[kIPR] - 0.5 * (u[kIV1] ** 2 + u[kIV2] ** 2 + u[kIV3] ** 2) / u[kIDN]

        def laws(u):
            e = u.double() - yb
            a = interior(blk, gm1 * e[kIPR]) / p
            b = interior(blk, gm1 * (eint(u.double()) - eint(yb))) / p
            out = []
            for t in (a, b):
                k = int(t.abs().argmax())
                at = tuple(int(x) for x in torch.nonzero(t.abs() == t.abs().flatten()[k])[0])
                out.append(f"{float(t.flatten()[k]):+.2e}@{at}")
            return out

        clamp = "none"
        bufs = dict(blk.named_buffers())
        mc = bufs.get("hydro.icorr.mass_corr")
        if has(mc) and mc.shape[0] > kIPR:
            m = mc.double()
            if tuple(m.shape[1:]) == tuple(Y.shape[1:]):
                m = interior(blk, m)
            m = m[kIPR]
            mask = None
            if masks is not None and masks.get(i) is not None:
                mm = masks[i]
                mask = mm.get(stage, None) if isinstance(mm, dict) else mm
            if mask is not None:
                m = torch.where(mask.to(m.device), m, torch.zeros_like(m))
            if float(m.max()) > 0.:
                k = int(m.argmax())
                clamp = str(tuple(int(x) for x in torch.nonzero(m == m.flatten()[k])[0]))
        en = laws(u0)
        ex = laws(Y)
        print(f"fast-pp {label} rank {rank} block {i} panel {panel_of(blk, i)} stage {stage}: "
              f"entry p'/p gm1E' {en[0]} eint {en[1]} | end p'/p gm1E' {ex[0]} eint {ex[1]} | "
              f"clamp cell {clamp}", flush=True)


def du0_split(blocks, mv, starts, w_ins, ybar_prevs, stage, masks, dt, rank, label):
    """--du0-split: at the given interior cells (the stage's mask of a --diag-cells DIR, else
    this stage's own VIC dry-gas clamp cells) split du0, the explicit stage tendency that
    enters the implicit solve, into the terms the hydro forward built it from, all on the
    row's scale max |u| of the stage input: Fv = -dt x the divergence of the x1 (vertical)
    face fluxes F1 (the register total minus the implicit solve's posted parts, the flux D was
    taken from), Fh = the same of the horizontal face fluxes F2 + F3, Pm = the x1
    face-pressure source P1 (on the sphere the metric part of the vertical pressure
    gradient; the gradient itself rides in F1's m1 row as the face p*), Mg = the metric
    sources with no flux (the coordinate forward on zero fluxes) and Sx = du0 + dt D, the
    rest (the forcings outside the divergence buffer D: gravity, Coriolis, ...), so
    du0 = Fv + Fh + Pm + Mg + Sx at every cell. recon is the reconstruction check
    max |D0 + Dv + Dh + Dp - D| / max |D| per row: the coordinate forward is affine in its
    flux arguments and the hydro used this divergence. For a multirate arm at stage >= 1
    the stage input is Y_{i-1} = Ybar_{i-1} + e: e_in is that fast deviation per row, p'
    its pressure linearised with the step's frozen gamma - 1 (multirate.gm1, the fast
    operator's own pressure law) over the input pressure, Gp' = -dt x the area-weighted x1
    face difference of the face-mean p' over the cell volume (the vertical pressure gradient
    of p' in the m1 row, the same form as the scheme's A P1 difference, which is printed as
    Gp for scale). Values: the signed term at the cell of max |du0| of the row (so the five
    terms add up to du0 there) and max |.| over the cells."""
    from snapy import kIDN, kIV1, kIV2, kIV3, kIPR

    def has(t):
        return t is not None and t.numel() > 0

    for i, (blk, v, u0) in enumerate(zip(blocks, mv, starts)):
        bufs = dict(blk.named_buffers())
        du0, D, F1, F2, F3, P1 = (bufs.get(k) for k in ("hydro.icorr.du0", "hydro.D", "hydro.F1",
                                                         "hydro.F2", "hydro.F3", "hydro.P1"))
        if not (has(du0) and has(D) and has(F1)):
            continue
        # F1 as registered is the stage's total after the implicit column solve posted its
        # own x1 mass (and momentum) flux into it; D was taken before that solve, so the
        # posted parts (register parts K_vic_*_1) are removed to get the flux D saw
        F1 = F1.clone()
        for key in ("hydro.K_vic_mass_total_1", "hydro.K_vic_momentum_t_1"):
            t = bufs.get(key)
            if has(t) and tuple(t.shape) == tuple(F1.shape):
                F1 = F1 - t
        u0i = interior(blk, u0).double()
        ref = u0i.abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
        mask = None
        if masks is not None:
            m = masks.get(i)
            mask = m.get(stage, None) if isinstance(m, dict) else m
        if mask is None:
            mc = bufs.get("hydro.icorr.mass_corr")
            if has(mc) and mc.shape[0] > kIPR:
                m = mc.double()
                if tuple(m.shape[1:]) == tuple(v["hydro_u"].shape[1:]):
                    m = interior(blk, m)
                mask = m[kIPR] > 0.
        if mask is None or not bool(mask.any()):
            continue
        mask = mask.to(u0i.device)
        coord = blk.module("coord")
        w_in = w_ins[i]
        zero1 = torch.zeros_like(F1)
        P1z = torch.zeros_like(P1) if has(P1) else None
        f2 = F2 if has(F2) else None
        f3 = F3 if has(F3) else None

        def fwd(a, b, c, p):
            return coord.forward(w_in, a, b, c, p).double()

        D0 = fwd(zero1, None, None, P1z)
        Dv = fwd(F1, None, None, P1z) - D0
        Dh = (fwd(zero1, f2, f3, P1z) - D0) if (f2 is not None or f3 is not None) else torch.zeros_like(D0)
        Dp = (fwd(zero1, None, None, P1) - D0) if has(P1) else torch.zeros_like(D0)
        Di = interior(blk, D.double())
        dscale = Di.abs().flatten(1).max(dim=1).values.clamp_min(1e-300)
        rec = (interior(blk, D0 + Dv + Dh + Dp) - Di).abs().flatten(1).max(dim=1).values / dscale
        d0 = du0.double()
        if tuple(d0.shape[1:]) == tuple(v["hydro_u"].shape[1:]):
            d0 = interior(blk, d0)
        if tuple(d0.shape[1:]) != tuple(u0i.shape[1:]):
            continue
        parts = {"du0": d0, "Fv": -dt * interior(blk, Dv), "Fh": -dt * interior(blk, Dh),
                 "Pm": -dt * interior(blk, Dp), "Mg": -dt * interior(blk, D0)}
        parts["Sx"] = parts["du0"] + dt * Di
        fast = {}
        if ybar_prevs is not None and ybar_prevs[i] is not None:
            yb = ybar_prevs[i].double()
            uf = u0.double()
            fast["e_in"] = interior(blk, uf - yb)
            try:
                gm1 = blk.state_storage("multirate.gm1")
            except Exception:
                gm1 = None
            il, iu = coord.il(), coord.iu()
            if has(gm1) and tuple(gm1.shape[:-1]) == tuple(uf.shape[1:-1]) and gm1.shape[-1] in (uf.shape[-1], iu - il + 1):
                g = torch.zeros(uf.shape[1:], dtype=torch.float64, device=uf.device)
                if gm1.shape[-1] == uf.shape[-1]:
                    g.copy_(gm1.double())
                else:  # the step's frozen gamma - 1 lives on the x1 interior; the ghost rows take the nearest cell
                    g[..., il:iu + 1] = gm1.double()
                    g[..., :il] = g[..., il:il + 1]
                    g[..., iu + 1:] = g[..., iu:iu + 1]
                gm1 = g

                def eint(u):
                    return u[kIPR] - 0.5 * (u[kIV1] ** 2 + u[kIV2] ** 2 + u[kIV3] ** 2) / u[kIDN]

                pp = gm1 * (eint(uf) - eint(yb))  # the cell p' of the fast deviation, full array
                pp[..., :il] = pp[..., il:il + 1]   # x1 ghost rows: the nearest interior cell, so the
                pp[..., iu + 1:] = pp[..., iu:iu + 1]  # boundary face means see no ghost garbage
                pf = torch.zeros_like(pp)       # face i = the lower face of cell i (the P1 layout)
                pf[..., 1:] = 0.5 * (pp[..., :-1] + pp[..., 1:])
                A1 = coord.face_area1().to(pp)
                V = coord.cell_volume().to(pp)

                def grad(pface):
                    g = torch.zeros_like(pp)
                    g[..., il:iu + 1] = (A1[..., il + 1:iu + 2] * pface[..., il + 1:iu + 2]
                                         - A1[..., il:iu + 1] * pface[..., il:iu + 1]) / V[..., il:iu + 1]
                    return -dt * g

                fast["p'/p"] = interior(blk, pp) / interior(blk, w_in.double()[kIPR]).abs().clamp_min(1e-300)
                fast["Gp'"] = interior(blk, grad(pf))
                if has(P1):
                    fast["Gp"] = interior(blk, grad(P1.double()))
        idx = torch.nonzero(mask)
        out = []
        for r, rname in ((kIDN, "rho"), (kIV1, "m1"), (kIPR, "E")):
            vals = parts["du0"][r][mask]
            a = int(vals.abs().argmax())
            at = tuple(int(x) for x in idx[a])
            sc = float(ref[r])
            eq = " + ".join(f"{n} {float(parts[n][r][mask][a]) / sc:+.2e}" for n in ("Fv", "Fh", "Pm", "Mg", "Sx"))
            mx = " ".join(f"{n} {float(parts[n][r][mask].abs().max()) / sc:.2e}" for n in ("Fv", "Fh", "Pm", "Mg", "Sx"))
            line = f"{rname}: du0 {float(vals[a]) / sc:+.2e}@{at} = {eq} (max|.| {mx})"
            if fast:
                fl = [f"e_in {float(fast['e_in'][r][mask].abs().max()) / sc:.2e}"]
                if r == kIV1 and "Gp'" in fast:
                    fl.append(f"p'/p {float(fast[chr(112) + chr(39) + '/p'][mask].abs().max()):.2e}")
                    for n in ("Gp'", "Gp"):
                        if n in fast:
                            fl.append(f"{n} {float(fast[n][mask][a]) / sc:+.2e}/{float(fast[n][mask].abs().max()) / sc:.2e}")
                line += "; fast: " + " ".join(fl)
            out.append(line)
        rec_txt = " ".join(f"{float(rec[r]):.1e}" for r in (kIDN, kIV1, kIPR))
        print(f"du0-split {label} rank {rank} block {i} panel {panel_of(blk, i)} stage {stage}: {int(mask.sum())} cells; "
              f"dt {dt:.6g}; recon rho/m1/E {rec_txt} | " + " | ".join(out), flush=True)


def row_max(blocks, mv, key, rows):
    """per row, the max over this rank's blocks of the interior max |.|"""
    out = torch.zeros(rows, dtype=torch.float64)
    for blk, v in zip(blocks, mv):
        t = interior(blk, v[key]) if key in v else interior(blk, blk.state_storage("multirate.e"))
        out = torch.maximum(out, t.abs().flatten(1).max(dim=1).values.double().cpu())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", help="lane-b panel checkpoint directory (panel-N.pt)")
    ap.add_argument("--init", default="checkpoint", choices=("checkpoint", "isothermal", "smooth"))
    ap.add_argument("--init-rd", type=float, default=287.0, help="gas constant of the isothermal/smooth init column [J/kg/K]")
    ap.add_argument("--init-t0", type=float, default=280.0, help="temperature of the isothermal/smooth init column [K]")
    ap.add_argument("--init-p0", type=float, default=1.0e5, help="bottom pressure of the isothermal/smooth init column [Pa]")
    ap.add_argument("--init-wind", type=float, default=0.0,
                    help="solid-body zonal wind of the init column [m/s] (u = wind x cos lat; 0: at rest)")
    ap.add_argument("--substeps", type=int, default=13)
    ap.add_argument("--control", action="store_true", help="the control arm: no multirate, the deck's step")
    ap.add_argument("--no-seam-correction", action="store_true")
    ap.add_argument("--fast-operator", choices=("B", "fb"),
                    help="integration/multirate/fast-operator of the arm (absent: the deck's, B)")
    ap.add_argument("--rho", type=float, default=3.0, help="big step = rho x the deck's acoustic step")
    ap.add_argument("--courant", type=float,
                    help="big step by its acoustic Courant number C_big = rho x cfl (overrides --rho)")
    ap.add_argument("--dt", type=float, help="fixed big step in seconds (overrides --rho and --courant)")
    ap.add_argument("--steps", type=int, default=1136)
    ap.add_argument("--warmup", type=int, default=10, help="steps left out of the timing")
    ap.add_argument("--baseline-step", type=int, default=10)
    ap.add_argument("--execution", default="cuda-graph", choices=("cuda-graph", "eager"))
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--implicit-scheme", type=int)
    ap.add_argument("--blocks-per-process", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-device", type=int,
                    help="pin every rank to this CUDA device (default: LOCAL_RANK); "
                         "a multi-rank run on a one-GPU host")
    ap.add_argument("--max-attempts", type=int, default=8, help="attempts per step, each at half the dt of the last")
    ap.add_argument("--no-retry", action="store_true", help="stop at the first redo flag instead of retrying")
    ap.add_argument("--redo-diag", type=int, default=0, metavar="N",
                    help="on the first N failed attempts print, per block, the retry causes and the VIC dry-gas "
                         "clamp's cells (count, columns, levels, state, increments)")
    ap.add_argument("--redo-diag-columns", type=int, default=8, metavar="N",
                    help="with --redo-diag: per stage the clamp cells by column (k, j) with count and level "
                         "range, the columns classed corner/edge/interior, and the N largest columns by count "
                         "(0 = every column); ADI thread 1797066326")
    ap.add_argument("--diag-cells-dump", metavar="DIR",
                    help="write the clamp cells of the first failed attempt (per block and stage, interior masks) "
                         "to DIR/panel-N.pt, for --diag-cells on a reference run")
    ap.add_argument("--diag-cells", metavar="DIR",
                    help="at step 1, attempt 1, print the stage parts (stage increment, du0, corr, fast e) at the "
                         "cells of DIR/panel-N.pt (a --diag-cells-dump of another run) for every stage, with the "
                         "cell of each maximum and the signed values at the cell of max |corr|")
    ap.add_argument("--ybar-stage", type=int, metavar="S",
                    help="with --du0-split, multirate arms: at step 1, attempt 1, run the forward of stage S "
                         "(>= 1) on Ybar_{S-1} alone (the previous stage's fast deviation e dropped from the "
                         "stage input, the EOS re-run); its du0-split line is labelled -ybar and gives Fv + Sx "
                         "on the slow state; the run is no longer the arm after that stage")
    ap.add_argument("--fast-vertical", action="store_true",
                    help="multirate arms: integration/multirate/vertical, the vertically implicit (m1, p') "
                         "column update inside every fast substep (ADI thread 1797051161)")
    ap.add_argument("--fast-vertical-courant", type=float, metavar="K",
                    help="with --fast-vertical: the relief time of one column update, K acoustic crossings of "
                         "the thinnest layer (SNAPY_MULTIRATE_VERTICAL_COURANT, default 2); 0 = the whole "
                         "substep (the 99bbdfb1 strength)")
    ap.add_argument("--fast-vertical-corner-skip", type=int, metavar="W",
                    help="with --fast-vertical: the corner null test of ADI thread 1797064501, the column update "
                         "leaves out the four (nghost + W)^2 corner squares of every block (the halo's corner "
                         "block, its edge strips and the W x W interior corner; W 0 = the halo corner block "
                         "only); SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP")
    ap.add_argument("--fast-seam-reconcile", choices=("stage", "substep"), default=None,
                    help="multirate arms on the sphere: where the fast flux's panel-seam faces are reconciled: "
                         "stage (default) = the per-stage seam-cell correction; substep = the owner's flux inside "
                         "every substep's halves, as the hydro's slow flux (SNAPY_MULTIRATE_SEAM_RECONCILE; "
                         "ADI thread 1797067064)")
    ap.add_argument("--budget", action="store_true",
                    help="print the global totals of mass and total energy (interior cells) after every step and "
                         "their relative change from the start (the lid-leak check of ADI thread 1797061234)")
    ap.add_argument("--fast-substep-cap", type=int, metavar="N",
                    help="multirate arms: run only the first N substeps of every stage's fast loop (tau and "
                         "the forcing per substep unchanged; SNAPY_MULTIRATE_SUBSTEP_CAP), so the next "
                         "stage's du0-split fast part is the deviation after N substeps")
    ap.add_argument("--du0-split", action="store_true",
                    help="at step 1, attempt 1, every stage: split du0 (the explicit tendency into the implicit "
                         "solve) at the --diag-cells cells (else this stage's own clamp cells) into -dt x the x1 "
                         "flux divergence, the horizontal one, the x1 face-pressure source, the metric sources "
                         "and the rest (forcings); multirate arms add the fast deviation of the stage input and "
                         "the x1 pressure-gradient term of its p'")
    ap.add_argument("--save-checkpoint", metavar="DIR",
                    help="write the end state as a lane-b panel checkpoint (panel-N.pt, ghosts included)")
    ap.add_argument("--host-segments", type=int, default=0,
                    help="scheduled host segments per step on this deck (expected d_host)")
    args = ap.parse_args()
    rank, world, local = rank_env()
    if args.cuda_device is not None:
        local = args.cuda_device
    os.environ["DEVICE"] = args.device
    os.environ["DEVICE_ID"] = str(local)
    device = torch.device(args.device, local) if args.device == "cuda" else torch.device("cpu")
    os.makedirs(args.out, exist_ok=True)

    if args.fast_substep_cap is not None:
        os.environ["SNAPY_MULTIRATE_SUBSTEP_CAP"] = str(int(args.fast_substep_cap))  # read by the multirate constructor
    if args.fast_vertical_courant is not None:
        os.environ["SNAPY_MULTIRATE_VERTICAL_COURANT"] = repr(float(args.fast_vertical_courant))
    if args.fast_vertical_corner_skip is not None:
        os.environ["SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP"] = str(int(args.fast_vertical_corner_skip))
    if args.fast_seam_reconcile is not None:
        os.environ["SNAPY_MULTIRATE_SEAM_RECONCILE"] = args.fast_seam_reconcile
    from snapy import Mesh, MeshOptions
    deck = patched_deck(args.deck, args)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(deck, f)
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    blocks = list(mesh.blocks)
    mv = []
    t0, cycle0 = 0., 0
    ckpt = []
    # the init column's gravity (positive, downward) from the deck's const-gravity
    init_grav = -float(((deck.get("forcing") or {}).get("const-gravity") or {}).get("grav1", -9.8))
    os.environ.setdefault("SNAPY_BLOCKS_PER_PROCESS", str(len(blocks)))
    for i, blk in enumerate(blocks):
        blk.to(device, torch.float64)
        w = dict(blk.named_buffers())["hydro.D"].detach().clone().zero_()
        if args.init == "checkpoint":
            if not args.checkpoint:
                sys.exit("--init checkpoint needs --checkpoint DIR")
            u, t0, cycle0 = load_checkpoint(args.checkpoint, blk, i)
            u = u.to(device)
            eos_of(blk).compute("U->W", [u, w])
            ckpt.append(u)
        else:
            isothermal_state(blk, w, panel_of(blk, i), smooth=args.init == "smooth",
                             rd=args.init_rd, t0=args.init_t0, p0=args.init_p0, grav=init_grav,
                             wind=args.init_wind)
        mv.append({"hydro_w": w})
    mv, _ = mesh.initialize(mv)
    for i, u in enumerate(ckpt):  # the checkpoint state bitwise, ghosts included
        mv[i]["hydro_u"].copy_(u)
        eos_of(blocks[i]).compute("U->W", [mv[i]["hydro_u"], mv[i]["hydro_w"]])
    mesh.set_cycle(cycle0)
    nrow = mv[0]["hydro_u"].shape[0]
    rows = list(ROWS) + [f"y{i}" for i in range(nrow - 5)]

    group = None
    if world > 1:
        import torch.distributed as dist
        port = int(os.environ.get("MASTER_PORT", "29500")) + 1
        dist.init_process_group("gloo", init_method=f"tcp://{os.environ.get('MASTER_ADDR', '127.0.0.1')}:{port}",
                                rank=rank, world_size=world)
        group = dist

    def allmax(t):
        if group is not None:
            group.all_reduce(t, op=group.ReduceOp.MAX)
        return t

    for i, blk in enumerate(blocks):
        why = blk.execution_capability(mv[i]).get("eager_reasons", [])
        if why and args.execution == "cuda-graph" and not args.no_strict:
            sys.exit(f"rank {rank} block {i}: capture refused: {why}")

    dt_acoustic = float(mesh.max_time_step(mv))
    dt_a = torch.tensor([dt_acoustic], dtype=torch.float64)
    if group is not None:
        group.all_reduce(dt_a, op=group.ReduceOp.MIN)
    dt_acoustic = float(dt_a[0])
    cfl = float(deck["integration"].get("cfl", 1.0))
    if args.dt:
        dt_big = args.dt
    elif args.courant:
        dt_big = args.courant * dt_acoustic / cfl
    else:
        dt_big = args.rho * dt_acoustic
    rho = dt_big / dt_acoustic
    courant = rho * cfl  # the big step's acoustic Courant number (the control's step is cfl x the unit-Courant step)
    arm = "control (its own step)" if args.control else f"multirate n={args.substeps}" + (f" {args.fast_operator}" if args.fast_operator else "")
    if not args.control and args.fast_vertical:
        arm += (f" vertical kappa {os.environ.get('SNAPY_MULTIRATE_VERTICAL_COURANT', '2')}"
                f" corner-skip {os.environ.get('SNAPY_MULTIRATE_VERTICAL_CORNER_SKIP', 'off')}")
    if not args.control and args.fast_seam_reconcile:
        arm += f" seam-reconcile {args.fast_seam_reconcile}"
    if rank == 0:
        print(f"gate: arm {arm}, execution {args.execution}{'' if args.no_strict else ' strict'}, "
              f"acoustic step {dt_acoustic:.6g} s at cfl {cfl}, big step {dt_big:.6g} s "
              f"(rho {rho:.4g}, C_big {courant:.4g}), rows {rows}, world {world}, t0 {t0}, cycle {cycle0}",
              flush=True)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    records = []
    diag_left = args.redo_diag
    dump_masks = {}
    cells_masks = None
    if args.diag_cells:
        cells_masks = {}
        for bi, blk in enumerate(blocks):
            f = os.path.join(args.diag_cells, f"panel-{panel_of(blk, bi)}.pt")
            if os.path.exists(f):
                cells_masks[bi] = torch.load(f)
    w_ins = None
    ybar_prev = None
    prev = None
    prev_recaptures = 0
    baseline = None
    t = t0
    cycle = cycle0
    stable, reason = True, ""
    identity_violations = []
    timed_wall = 0.      # the old reading: the whole step, diagnostics included
    timed_forward = 0.   # the forward calls only (Xi 1796712423)
    timed_sim = 0.
    timed_steps = 0
    attempts_total = 0
    retries_total = 0
    redone_wall_total = 0.

    def budget():
        """the global totals of mass and total energy over the interior cells (ADI
        thread 1797061234: a lid that lets the fast m1 through must show up here)"""
        from snapy import kIDN, kIPR
        tot = torch.zeros(2, dtype=torch.float64)
        for blk, v in zip(blocks, mv):
            V = interior(blk, blk.module("coord").cell_volume().to(v["hydro_u"]).double())
            u = interior(blk, v["hydro_u"]).double()
            tot[0] += float((u[kIDN] * V).sum())
            tot[1] += float((u[kIPR] * V).sum())
        if group is not None:
            tot = tot.to(device)
            group.all_reduce(tot, op=group.ReduceOp.SUM)
            tot = tot.cpu()
        return float(tot[0]), float(tot[1])

    budget0 = budget() if args.budget else None
    if args.budget and rank == 0:
        print(f"budget step 0 mass {budget0[0]:.15e} energy {budget0[1]:.15e}", flush=True)
    for k in range(1, args.steps + 1):
        sync()
        start = time.perf_counter()
        forward_wall = 0.
        redone_wall = 0.
        attempts = 0
        # the pre-step state, for a retry at a halved dt (harness bookkeeping,
        # outside the timed region; the driver's own restore is not bound)
        saved = [{key: v[key].clone() for key in v} for v in mv]
        if args.control:
            dt_k = torch.tensor([float(mesh.max_time_step(mv))], dtype=torch.float64)
            if group is not None:
                group.all_reduce(dt_k, op=group.ReduceOp.MIN)
            dt = float(dt_k[0])
        else:
            dt = dt_big
        while True:
          attempts += 1
          attempt_forward = 0.
          stage_hits = []
          norm = [0.] * nrow
          inc = [0.] * nrow
          for s in range(4):
              ref = allmax(row_max(blocks, mv, "hydro_u", nrow))
              starts = [v["hydro_u"].clone() for v in mv]
              if s == 0:
                  step_starts = [u.clone() for u in starts]  # u0, the step start the fast loops restart from
              ybar_here = False
              if args.ybar_stage is not None and s == args.ybar_stage and k == 1 and attempts == 1 and not args.control:
                  # the stage forward on Ybar_{s-1} alone: the previous stage's fast deviation e is
                  # dropped from the stage input (Ybar's ghosts are the exchanged ones); the run is
                  # no longer the arm after this stage
                  if ybar_prev is None:
                      sys.exit("--ybar-stage needs a stage >= 1 of a multirate arm")
                  for blk, v, yb in zip(blocks, mv, ybar_prev):
                      v["hydro_u"].copy_(yb)
                      eos_of(blk).compute("U->W", [v["hydro_u"], v["hydro_w"]])
                  starts = [v["hydro_u"].clone() for v in mv]
                  ybar_here = True
              if (args.du0_split or args.ybar_stage is not None) and k == 1 and attempts == 1:
                  w_ins = [v["hydro_w"].clone() for v in mv]  # the stage input the forward reads
              sync()
              f0 = time.perf_counter()
              mesh.forward(mv, dt, s)
              sync()
              attempt_forward += time.perf_counter() - f0
              # the stage increment's norm on the same scale, both arms: the
              # state's own evolution, to read the multirate norm against
              di = torch.zeros(nrow, dtype=torch.float64)
              for blk, v, u0 in zip(blocks, mv, starts):
                  di = torch.maximum(di, interior(blk, v["hydro_u"] - u0).abs().flatten(1).max(dim=1).values.double().cpu())
              di = allmax(di)
              if not args.control:
                  dl = allmax(row_max(blocks, mv, "multirate.e", nrow))
              for r in range(nrow):
                  if float(ref[r]) > 0.:
                      inc[r] = max(inc[r], float(di[r]) / float(ref[r]))
                      if not args.control:
                          norm[r] = max(norm[r], float(dl[r]) / float(ref[r]))
              if diag_left > 0 or args.diag_cells_dump:
                  stage_hits.append(clamp_hits(blocks, mv, starts, s))
              if cells_masks is not None and k == 1 and attempts == 1:
                  cells_report(blocks, mv, starts, s, cells_masks, rank, arm.split()[0])
              if args.diag_cells_dump and k == 1 and attempts == 1:
                  for bi, blk in enumerate(blocks):
                      mc = dict(blk.named_buffers()).get("hydro.icorr.mass_corr")
                      if mc is not None and mc.numel():
                          from snapy import kIPR as _kIPR
                          m = mc.double()
                          if tuple(m.shape[1:]) == tuple(mv[bi]["hydro_u"].shape[1:]):
                              m = interior(blk, m)
                          dump_masks.setdefault(bi, {})[s] = (m[_kIPR] > 0.).cpu()
              if (args.du0_split or args.ybar_stage is not None) and k == 1 and attempts == 1:
                  if args.du0_split:
                      du0_split(blocks, mv, starts, w_ins, ybar_prev, s, cells_masks, dt, rank,
                                arm.split()[0] + ("-ybar" if ybar_here else ""))
                  if not args.control:
                      if args.du0_split:
                          fast_pp_report(blocks, mv, step_starts, w_ins, s, cells_masks, rank, arm.split()[0])
                      ybar_prev = [blk.state_storage("multirate.ybar").clone() for blk in blocks]
              del starts
          flag = int(mesh.check_redo(mv))
          marks = [0, 0]
          for blk in blocks:
              eos = eos_of(blk)
              if hasattr(eos, "limiter_marks"):
                  m = eos.limiter_marks()
                  if m.numel() >= 2:
                      marks = [max(marks[0], int(m[0])), max(marks[1], int(m[1]))]
          finite = all(bool(torch.isfinite(v["hydro_u"]).all()) for v in mv)
          glob = allmax(torch.tensor([float(flag != 0), float(marks[0]), float(marks[1]), float(not finite)],
                                     dtype=torch.float64))
          forward_wall += attempt_forward  # every attempt is part of the arm's cost (Xi 1796713662)
          if glob[0] > 0 and diag_left > 0:
              diag_left -= 1
              redo_diag(blocks, mv, saved, stage_hits, k, attempts, dt, nrow, rank, ncols=args.redo_diag_columns)
          if glob[0] > 0 and attempts < args.max_attempts and not args.no_retry:
              # a redo: the step is retried at a halved dt from the saved state,
              # as the driver does; the time of the redone attempt is kept apart
              redone_wall += attempt_forward
              for v, sv in zip(mv, saved):
                  for key in v:
                      v[key].copy_(sv[key])
              dt *= 0.5
              continue
          break
        if args.diag_cells_dump and k == 1 and dump_masks:
            os.makedirs(args.diag_cells_dump, exist_ok=True)
            for bi, blk in enumerate(blocks):
                if bi in dump_masks:
                    torch.save(dump_masks[bi], os.path.join(args.diag_cells_dump, f"panel-{panel_of(blk, bi)}.pt"))
            if rank == 0:
                print(f"diag-cells: clamp masks of step 1 attempt 1 written to {args.diag_cells_dump} "
                      f"({sum(int(m.sum()) for d in dump_masks.values() for m in d.values())} cells over stages)", flush=True)
        attempts_total += attempts
        retries_total += attempts - 1
        redone_wall_total += redone_wall
        sync()
        wall = time.perf_counter() - start
        cycle += 1
        mesh.set_cycle(cycle)
        t += dt
        rep = mesh.execution_report()
        recaps = mesh.execution_recaptures()
        new_recaps = recaps[prev_recaptures:]
        prev_recaptures = len(recaps)
        delta = {key: rep[key] - prev[key] for key in rep} if prev else None
        viol = []
        if rep.get("eager", 0) != 0:
            viol.append(f"eager {rep['eager']}")
        # the identities are read after all of a step's attempts: a step of A
        # attempts replays every graph A times and runs every scheduled host
        # segment A times (Zoey, recheck of 58c792c4)
        if k == 1:
            if not (rep["captures"] == rep["graphs"] > 0 and rep["replays"] == rep["graphs"] * attempts):
                viol.append(f"step 1: captures {rep['captures']} graphs {rep['graphs']} replays {rep['replays']} "
                            f"(attempts {attempts})")
            if rep.get("host", 0) != args.host_segments * attempts:
                viol.append(f"step 1: host {rep.get('host', 0)} != {args.host_segments} x {attempts} attempts")
        else:
            if delta["replays"] != rep["graphs"] * attempts:
                viol.append(f"d_replays {delta['replays']} != graphs {rep['graphs']} x {attempts} attempts")
            if delta.get("host", 0) != args.host_segments * attempts:
                viol.append(f"d_host {delta.get('host', 0)} != {args.host_segments} x {attempts} attempts")
            if not new_recaps and (delta["captures"] != 0 or delta.get("cuts", 0) != 0):
                viol.append(f"captures/cuts moved without a re-capture: d_captures {delta['captures']} d_cuts {delta.get('cuts', 0)}")
            if new_recaps and delta["captures"] != len(new_recaps):
                # a re-capture step: one capture per listed re-capture, no more
                viol.append(f"d_captures {delta['captures']} != the {len(new_recaps)} re-captures listed")
            if new_recaps and delta.get("recaptures", 0) != len(new_recaps):
                viol.append(f"d_recaptures {delta.get('recaptures', 0)} != the {len(new_recaps)} re-captures listed")
        if args.execution == "cuda-graph" and not args.no_strict:
            identity_violations += [f"step {k}: {v}" for v in viol]
        rec = {"step": k, "t": t, "dt": dt, "wall": wall, "forward_wall": forward_wall,
               "attempts": attempts, "redone_wall": redone_wall,
               "growth_norm": norm, "stage_increment_norm": inc,
               "redo_flag": int(glob[0] > 0), "floor_mark": int(glob[1] > 0), "nan_mark": int(glob[2] > 0),
               "finite": not bool(glob[3] > 0), "report": rep, "delta": delta,
               "recaptures": new_recaps, "identity_violations": viol}
        records.append(rec)
        if k > args.warmup:
            timed_wall += wall
            timed_forward += forward_wall
            timed_sim += dt
            timed_steps += 1
        if k == args.baseline_step:
            baseline = list(norm)
        if args.budget:
            bm, be = budget()
            if rank == 0:
                print(f"budget step {k} mass {bm:.15e} energy {be:.15e} "
                      f"dmass/mass0 {(bm - budget0[0]) / budget0[0]:+.3e} denergy/energy0 {(be - budget0[1]) / budget0[1]:+.3e}",
                      flush=True)
        if rank == 0:
            print(f"step {k} wall={wall:.4f} forward={forward_wall:.4f} attempts={attempts} dt={dt:.6g} "
                  f"growth_norm={['%.3e' % x for x in norm]} "
                  f"stage_increment_norm={['%.3e' % x for x in inc]} "
                  f"redo={rec['redo_flag']} floor={rec['floor_mark']} nan={rec['nan_mark']} finite={rec['finite']} "
                  f"report={ {x: rep[x] for x in ('captures', 'graphs', 'replays', 'eager', 'host', 'cuts', 'recaptures') if x in rep} }"
                  f"{' delta=' + str({x: delta[x] for x in ('captures', 'replays', 'eager', 'host', 'cuts') if x in delta}) if delta else ''}"
                  f"{' RECAPTURE ' + ' | '.join(new_recaps) if new_recaps else ''}"
                  f"{' VIOLATION ' + '; '.join(viol) if viol else ''}", flush=True)
        prev = rep
        if attempts > 1 and not args.control and stable:
            # a retry at a halved dt counts as growing for the multirate arm
            # (section 7 (iv-b)); the run goes on so the report is complete
            stable, reason = False, f"retry at a halved dt at step {k}"
        if rec["redo_flag"] or rec["floor_mark"] or rec["nan_mark"] or not rec["finite"]:
            stable, reason = False, ("redo flag after the attempts" if rec["redo_flag"] else "floor mark"
                                     if rec["floor_mark"] else "nan mark" if rec["nan_mark"] else "non-finite state")
            break

    growth = None
    inc_growth = None
    if len(records) >= args.baseline_step:
        b = records[args.baseline_step - 1]["stage_increment_norm"]
        e = records[-1]["stage_increment_norm"]
        inc_growth = {rows[r]: (e[r] / b[r] if b[r] > 0 else None) for r in range(nrow)}
    if baseline is not None and records and not args.control:
        end = records[-1]["growth_norm"]
        growth = {rows[r]: (end[r] / baseline[r] if baseline[r] > 0 else None) for r in range(nrow)}
        over = [r for r, g in growth.items() if g is not None and g > 2.]
        if over and stable:
            stable, reason = False, f"growth factor above 2 at the end: {over}"
    summary = {"stable": stable, "reason": reason, "accepted_steps": len(records),
               "timed_steps": timed_steps, "timed_wall": timed_wall, "timed_forward": timed_forward,
               "attempts_total": attempts_total, "retries_total": retries_total,
               "redone_wall_total": redone_wall_total,
               "timed_simulated": timed_sim,
               "wall_per_simulated_second": (timed_wall / timed_sim) if timed_sim > 0 else None,
               "forward_per_simulated_second": (timed_forward / timed_sim) if timed_sim > 0 else None,
               "baseline": baseline, "growth_factor_end_over_baseline": growth,
               "stage_increment_growth_end_over_baseline": inc_growth,
               "identity_violations": identity_violations,
               "final_report": records[-1]["report"] if records else None,
               "recaptures_total": prev_recaptures}
    out = {"rank": rank, "world": world, "device": str(device), "arm": arm, "control": args.control,
           "substeps": None if args.control else args.substeps,
           "seam_correction": not args.no_seam_correction, "fast_operator": args.fast_operator,
           "rho": rho, "courant": courant, "cfl": cfl,
           "dt_acoustic": dt_acoustic,
           "dt_big": dt_big, "execution": args.execution, "strict": not args.no_strict,
           "deck": os.path.abspath(args.deck), "checkpoint": args.checkpoint, "init": args.init,
           "t0": t0, "cycle0": cycle0, "rows": rows, "records": records, "summary": summary}
    with open(os.path.join(args.out, f"rank-{rank}.json"), "w") as f:
        json.dump(out, f, indent=1)
    if args.save_checkpoint:
        from regrid_checkpoint import save_panel
        os.makedirs(args.save_checkpoint, exist_ok=True)
        for i, blk in enumerate(blocks):
            save_panel(os.path.join(args.save_checkpoint, f"panel-{panel_of(blk, i)}.pt"), mv[i]["hydro_u"],
                       torch.tensor([t, float(cycle)], dtype=torch.float64))
    if rank == 0:
        print(f"gate: {'STABLE' if stable else 'GROWING'}{(' (' + reason + ')') if reason else ''}; "
              f"{len(records)} steps; forward-only wall per simulated second {summary['forward_per_simulated_second']} "
              f"(whole step incl. diagnostics {summary['wall_per_simulated_second']}); "
              f"attempts {attempts_total} for {len(records)} steps, retries {retries_total}, "
              f"time in redone attempts {redone_wall_total:.3f} s; "
              f"identity violations {len(identity_violations)}; re-captures {prev_recaptures}; "
              f"growth {growth}; stage-increment growth {inc_growth}", flush=True)
    if group is not None:
        group.destroy_process_group()
    return 0 if stable and not identity_violations else 1


if __name__ == "__main__":
    sys.exit(main())
