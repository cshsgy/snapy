# Durran & Blossey 2012, "Implicit-Explicit Multistep Methods for Fast-Wave-Slow-Wave Problems", Mon. Wea. Rev. 140, 1307-1325
Source read: author-site PDF atmos.washington.edu/~durrand/pdfs/AMS/2012_Durran_Blossey_MWR.pdf (19 pages, text in refs/raw/durran_blossey2012.txt). Sections read: abstract, 2 "Formulation of IMEX multistep methods" (eqs 1-2), 3b "The Euler equations" (eqs 18-22), 5 "Discussion and conclusions".

## What it says
- Problem class: du/dt = f(u) + L u, "where ... L is the matrix associated with a linear operator that includes processes with short time scales (such as sound and/or gravity wave propagation), and all remaining terms are collected in f(u), including those responsible for advection" (Sec 2, eq 1); the IMEX multistep scheme treats L implicitly and f explicitly with a shared set of a_k coefficients (eq 2).
- Scope: "fast-wave-slow-wave problems in which the fast wave has relatively low amplitude and need not be accurately simulated" (abstract); test problems are the oscillation equation and the linearized 2-D compressible Boussinesq system (eqs 18-21: u, w, b, P), plus nonlinear gravity-wave tests.
- No species, moisture or tracer transport, no conservation discussion of scalars.

## Relevance to #454
Only as the general framework: the implicit operator is the linear fast part (acoustic/gravity), advection stays explicit; composition transport is not part of the implicit operator in this framework at all. It gives no guidance on pairing or cancelling species transfers; I cite it only for the framework statement, not for any claim about species.
