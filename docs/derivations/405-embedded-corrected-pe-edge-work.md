# Corrected-PE work at the lateral edges of the embedded mask (#405)

With `flux-covariance: true`, embedded gravity books the x2/x3 covariance (#289) together with its O(dx1²) partner, the corrected-PE gravity work. That work is booked only on cells whose 3-point x1 slope reads regular fluid: the per-cell mask m (`EBGravity::cpe_cells`). This note shows which work makes E + PE + P telescope exactly when m varies from column to column, and that the term vanishes where m is uniform.

## Setting
Cartesian grid, uniform cell volume V in the region considered, regular cells (flags 0, so every face is fully open). For one column, S is the 3-point x1 slope of `centroid_slope_stencil`: centred in the interior, one-sided through the first and last three cells of the block's x1 range. It acts on the x1 index alone, with the same weights in every column. g is grav1 and σ² = <(x1 − r_c)²> = dx1²/12. The corrected PE of the booked cells is

    P = Σ_c m_c V (−g σ²) (S ρ)_c ,                                   (1)

which is linear in ρ. For any density change Δρ,

    ΔP = −g σ² V Σ_c m_c (S Δρ)_c .                                   (2)

The booked gas-energy work must be ΔE_P = −ΔP. Then E + PE + P changes only by what E + PE already conserves: the face fluxes telescope, and the face-centroid work W[M] cancels the PE flux.

## The x1 part
The regular path books, cell by cell, K¹_c = g σ² (S Δρ¹)_c with Δρ¹ = −dt (A₊G₊ − A₋G₋)/V from the x1 mass flux (`corrected_pe_work`). Restricted to the mask, Σ_c m_c V K¹_c = g σ² V Σ_c m_c (S Δρ¹)_c = −ΔP¹ exactly. This is what the embedded booking does already.

## The x2 part
Write the x2 density change of cell (j, k) (column j, row k) as

    Δρ²_{j,k} = −(dt/Δx₂) (G_{j+½,k} − G_{j−½,k}) ,

with G the total mass flux through the x2 face (dry plus species rows), single-valued on every face. Insert this in (2) and collect by face. Face j+½ enters column j with −G and column j+1 with +G, both through the same weights S_{ik}, since the x1 grid is shared:

    ΔP² = −g σ² V (dt/Δx₂) Σ_faces Σ_i (m_{j+1,i} − m_{j,i}) Σ_k S_{ik} G_{j+½,k} .   (3)

Each face contributes only where the mask switches across it in the booking row i. In a region where m is uniform along x2, every term cancels, and the x2 part needs no work there. That is why the regular path, where m ≡ 1 along whole rows, books none.

## The edge work
For each booked cell (m_{j,i} = 1), book

    K^e_{j,i} = g σ² [ −(1 − m_{j+1,i}) (S q₊)_i + (1 − m_{j−1,i}) (S q₋)_i ] ,
    q± = dt A_{j±½} G_{j±½} / V ,                                    (4)

which is `corrected_pe_work` applied to the density change that the x2 mass flux carries through a face where the mask switches. Summing (4) over the booked cells:

- Where m_{j,i} = 1 and m_{j+1,i} = 0, the face term of (3), −g σ² V (dt/Δx₂)(0 − 1)(S G)_i, is matched by V K^e from column j, with the sign reversed.
- Where m_{j,i} = 0 and m_{j+1,i} = 1, it is matched by the q₋ term of column j+1.
- Where both are booked or both are not, (3) has no term and (4) books nothing.

So Σ_c V K^e_c = −ΔP² exactly, and with the x1 part

    Δ(E + PE + P) = 0                                                  (5)

to round-off, for any geometry-only mask. x3 faces are identical, with Δx₃ and G through the x3 faces.

## Properties used by the implementation and its tests
- **Rest:** at rest every mass flux is zero, so K¹ = K^e = 0 and the isothermal rest state stays a fixed point.
- **No mask edges:** where m ≡ 1 (no cut cell anywhere) K^e ≡ 0, so the geometry-free equivalence and the (historical) pair check are unchanged. The pair check was removed from the tests in the trim (`261cd63d`, `19fd8638` before the rebase). It can be reproduced from the pre-trim module: `git show c451c119907c46b5d75590f6f430a9fb74294a08:tests/test_eb_flux_covariance.py > tests/test_eb_flux_covariance.py`.
- **Halo:** (4) reads m one column beyond the block (m_{j±1}) and the shared face flux G_{j±½}. m is computed from the block's geometry including the ghost columns, so at a block seam each side knows the other's mask. The face where the mask switches books its work once, in the booked cell on its side, with the same G on both blocks.
- **Mask margin:** state redistribution writes within one cell of a small cut cell, diagonals included (its neighbourhood box is at most ±1 per axis). m therefore books a cell only if no input of its own x1 slope lies within that box of a cut or covered cell. The inputs are read from the stencil `corrected_pe_works` uses, so every case is covered by construction:

  | booked row | slope inputs | must be out of reach of redistribution |
  |---|---|---|
  | interior (centred) | i−1, i, i+1 | i−2 .. i+2 |
  | lower physical x1 end | is, is+1, is+2 | is−1 .. is+3 |
  | upper physical x1 end | ie−3, ie−2, ie−1 | ie−4 .. ie |
  | next to an x1 seam (centred, the neighbour's row) | i−1, i, i+1 | i−2 .. i+2, in the halo geometry |

  Redistribution then does not change any density that (1) reads, so transport is the only density change P sees.
  - Two earlier versions missed part of this. An axial-only dilation missed cut cells on a diagonal: over a ramp, redistribution wrote to booked slope inputs and E + PE + P drifted 3.4e-9. A box dilation (x1 ±2) missed the fourth row from a physical x1 end, which the one-sided slope's reach needs: with a floor at 2075 m under the reflecting top, E + PE + P drifted 2.3e-8. The ramp and wall cases of `test_conservation` in `tests/test_eb_flux_covariance.py` cover both.
  - The reach is taken on the geometry redistribution itself sees: the owned box extended across seams by its own exchange (wrapped on a single-block periodic axis), then mapped back to the block's cells. The mask one column past a seam needs the neighbour's geometry two columns deep, so a mask built from the installed ghost layers alone fails with one ghost layer: its dilation wrapped at the edge of the block's tensor. On a 300 m step split along x2 with one ghost layer, the two blocks then disagreed on the mask of the column past the seam, and two blocks differed from one by 2.2e-5 with E + PE + P drifting 6.9e-9. The one-ghost-layer case of `test_seams` covers this.
- **One-sided ends:** the x1 slope is one-sided at the physical x1 ends, exactly as in the regular path. (3) and (4) use the same S in every column, so the cancellation does not depend on it.
- **x1 seams:** S in (1) is the slope of the whole column. At an internal x1 seam, a seam cell must therefore take the centred slope that one block takes, not a one-sided one. The x1 booking does this already (`corrected_pe_work_seam` on the density change, with the neighbour's row past the seam). The edge work (4) does the same with q±: their row past the seam is exchanged before the slope.
  - Before this was added, a mask edge crossing an x1 seam made two blocks differ from one by 1.0e-5, and E + PE + P drifted 1.1e-9.
  - With it, both are exact (`test_seams` in `tests/test_eb_flux_covariance.py`).

## What the onset checks verify, and what they do not
The onset gate (CANOE-51) is the growth rate of a seeded convective roll with embedded gravity on a geometry with **no cut cells**, compared with the flat, geometry-free run with `flux-covariance: true`. The run is inviscid, with eps = 4e-3 over 150 time units, and the rate is a least-squares fit of log |amplitude| (seeded minus unseeded run) over the last half of the run, t = 75–150. Against the flat rate 0.03918 (nz 64), the pair gives +4.03% / +0.48% / +0.07% at nz 16 / 32 / 64. This shows that, without terrain, the embedded pair reproduces the regular scheme.

**Onset over terrain is not verified.** Over a 0.05-high cos² ridge, the fitted rate depends on the fitting window: the amplitude stalls near t ≈ 110–125 and then grows again. Rates with the pair on, relative to 0.03918:

| nz | last half (t = 75–150) | third quarter (t = 75–112.5) |
|---|---|---|
| 16 | 0.02481 (−36.7%) | 0.03427 (−12.5%) |
| 32 | 0.03359 (−14.3%) | 0.03983 (+1.7%) |
| 64 | 0.03693 (−5.7%) | 0.03882 (−0.9%) |

These ridge numbers do not gate. That interference between modes coupled by the ridge causes the stall is an untested hypothesis. The ridge onset is to be measured independently, with a fitting window stated up front.
