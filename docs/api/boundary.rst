Boundary Module
===============

.. module:: snapy

Classes
-------

BoundaryFuncOptions
~~~~~~~~~~~~~~~~~~~

.. class:: BoundaryFuncOptions

   Options for boundary functions.

   .. method:: dir() -> int

      Get the boundary direction.

      :return: Direction index
      :rtype: int

EmbeddedBoundaryGeometry
~~~~~~~~~~~~~~~~~~~~~~~~

Install stationary Cartesian obstacles before initialization. Supply a level
set at all block vertices, including ghost vertices. Positive values denote
fluid. Tensor spatial axes are (x3, x2, x1). For a two-dimensional obstacle,
extrude the level set through both vertices of the inactive axis.

.. code-block:: python

   z, y, x = (block.buffer("coord." + name) for name in ("x3f", "x2f", "x1f"))
   zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
   phi = xx.square() + yy.square() - radius**2
   geometry = snapy.EmbeddedBoundaryGeometry.from_level_set(phi, x, y, z)
   block.set_embedded_boundary(geometry)

For Cartesian terrain beneath a height graph, use
``from_height_field(height, x1f, x2f, x3f)``. Here x1 is vertical and
``height[k, j]`` is the elevation at horizontal vertex ``(x2f[j], x3f[k])``.
With vertical gravity, the solver reconstructs the pressure perturbation
at the wall from two fluid-volume averages and the normal momentum equation.
It uses the total density and pressure, so it also holds where the
composition of a moist atmosphere varies along the wall.
The wall acceleration includes the local terrain curvature and horizontal
wind. Where the upper fluid stencil is unavailable or the reconstructed
state is inadmissible, the solver uses its limited wall reconstruction.
Restart files preserve the height graph.

For smooth two-dimensional ridges, the Agnesi example sets
``level-set-velocity: true`` under ``dynamics`` (default ``false``). This uses
the stationary slip condition :math:`w-u H_x=0` at terrain height :math:`H(x)`.
Two fluid-volume averages determine a quadratic in height above the terrain
for :math:`w-u H_x`. Its face averages supply vertical velocity to the
Riemann solver next to the wall. This option requires Cartesian embedded
gravity, uniform x2 spacing with at least two ghost cells, and an
x3-independent height field wholly inside the lowest x1 row. Every terrain
vertex, including those in ghost columns, must lie below the row's top face.

Alternatively, use ``from_metrics`` with the fluid volume fraction, fluid
centroid, three staggered face fractions and centroids, outward wall area
vector, wall centroid, and the three coordinate face arrays. Centroids are in
physical coordinates. Vector components are ordered (x1, x2, x3). The flag
values are 0 for regular, 1 for cut or wall-adjacent, and 2 for covered.

On gnomonic-equiangle cubed-sphere blocks, construct the mapped geometry with
``from_cubed_sphere_level_set(phi, x1f, x2f, x3f, panel)``. Supply radius in
length units and the two angular face axes in radians. Panel IDs 0 through 5
denote +X, +Y, -X, +Z, -Y, -Z respectively. Give the level set the same
physical value on shared vertices, including edges joining different panels.
The radius must stay positive and both angular coordinates must stay strictly
between -pi/2 and pi/2 through the ghost faces.

Mapped centroids and wall vectors use global Cartesian XYZ. The three
``face_area_vector`` arrays store open vector areas pointing in the direction of
increasing radius, first panel angle, or second panel angle. Each vector is
the integral of the surface normal over the aperture. The scalar area is
``background_face_area[d] * face_fraction[d]``. To supply mapped metrics
directly, use ``from_cubed_sphere_metrics`` with these vector areas after
``face_centroid``, and the panel ID after the three coordinate axes.

Cubed-sphere transport evaluates the Riemann flux on each open face and the
pressure force on each stationary wall in a common Cartesian frame. Weighted
state redistribution uses fluid volumes and physical centroids across panel
edges and cube corners, including for species and passive tracers. Enable
flux in every direction with more than one global cell. A single radial
layer retains pressure forces on both spherical surfaces. Set
``conserve-axial-momentum: off``, ``flux-covariance: false``, and
``x1-mass-covariance: false`` for mapped embedded boundaries.

Each block's exchange and reconstruction caches span the entire six-panel
mesh. Stage exchanges also gather fields over all owned cells into global
tensors. For a panel with ``n`` cells on each angular axis and ``nr`` radial
cells, each gathered field has ``6 * n * n * nr`` entries per component on
each participating block. Account for this replicated memory and communication
when choosing the resolution and number of blocks per process.

Cartesian embedded boundaries also support vertical implicit correction with
schemes 1 and 9, HLLC or LMARS wall pressure, and a single block through the
resolved vertical direction with reflecting ends. See the column and wall
settings in :doc:`../user_guide/configuration`. Mapped embedded boundaries
require explicit transport. Both use total-state dynamics with the
ideal-gas, ideal-moist, or moist-mixture EOS. Explicit transport and vertical
implicit schemes 1 and 9 support experimental vertical gravity for Cartesian
FP64 dynamics with any of these three EOS types and any number of vapor and
condensate species, second-order conversion, and ``x1-mass-covariance``
disabled. ``flux-covariance`` is supported with explicit transport: it adds
the x2/x3 covariance, built from the normalized face states, together with
its O(dx1^2) partner, the corrected-PE gravity work, the pair the regular
path books (#405). Both are dropped where the x1 stencil reaches a cut or
covered cell; with the key off, embedded gravity books neither. Gravity requires a resolved, nonperiodic vertical direction and
zero passive scalars, and a mesh split along x2 or x3 needs at least two
ghost layers (#422). The well-balanced reference is a dry isothermal
hydrostatic state with reference-state ``Pref`` at the bottom of the domain
and the temperature ``eb-background-temperature`` under ``dynamics``. When
that key is 0 (the default), ``reference-state`` ``Tref`` is used, so it must
be set for moist decks whose ``Tref`` is the thermodynamic reference 0.
Vapor and condensates are departures from this reference: the potential
energy, the gravitational work and the redistribution limiter use the total
density (dry plus species), and a moist column at rest is balanced to
truncation error. Cut-cell redistribution measures a moist state against the
reference split by the stage-input vapor mass fractions, with the equation of
state's energy of that moist state at the reference pressure. A vapor column
at rest whose total density and pressure equal the reference's therefore
stays at rest to round-off on cut cells. Condensates depart from zero, as
before, so a column carrying condensate is not covered. Sedimentation runs on
cut cells: the settling flux is sealed at closed faces, so the terrain surface
keeps what settles in the lowest fluid cell of each column like the flat
floor, covered cells never donate, and the settling mass flux enters the
gravitational work with the other species mass fluxes.
Embedded diffusive fluxes remain unsupported. Assign geometry to every block
of a decomposed mesh, including blocks containing
only fluid. Restarts store geometry and resume the accepted state. Input
decks and checkpoints containing the former Boolean solid mask must be
recreated with the geometry interface.

External outflow and extrapolation
---------------------------------

For ``ideal-gas``, ``ideal-moist``, and ``moist-mixture``, ``outflow`` is a
characteristic radiation condition about the fixed initial state. Outgoing
acoustic and advected perturbations are copied from the nearest interior cell;
incoming perturbations are zero. Mode speeds use the current outward normal
velocity and EOS sound speed, including backflow and supersonic flow. Zero-speed
modes are retained. Each ghost cell keeps its own initial background, so an
unperturbed stratified profile is preserved. All perturbations, including tracer
mixing ratios, are reduced together if necessary to preserve admissibility.
There is no sponge layer.

Initialize valid density, pressure, composition, velocity, and tracer mixing
ratios throughout the grid, including all ghost layers, before initialization.
The background is captured as independent copies before physical boundary fills.
To launch a pulse relative to a uniform background, initialize the uniform state
first, then add the pulse to the evolving state.

Use ``extrapolation`` for the previous nearest-interior-cell copy condition.
``shallow-water`` outflow keeps this copy behavior. Auxiliary scalar fields such
as positivity factors also use copying; transported tracers use the hydro
characteristic context. Other EOS types are rejected for characteristic outflow.

Restart files now include ``boundary_reference_w`` and, when tracers are
present, ``boundary_reference_r``. Characteristic outflow rejects old restart
files without these fields: initialize afresh or select ``extrapolation``.
The references are restored on the state device and dtype.

The C++ callback signature is unchanged, but ``BoundaryFuncOptions`` now carries
EOS, coordinate, and reference tensors. Rebuild compiled custom callbacks.
Characteristic outflow faces operate on primitives and convert only their
ghosts back to conserved variables. Other face callbacks receive the requested
representation. Consecutive radiating faces share a conversion; their ghosts
are committed before the next nonradiating callback. Faces are filled in x1, x2, x3 order; internal process faces and
collapsed dimensions are skipped.

For manual Python boundary fills, use
``block.apply_boundaries(vars, hydro, tracers=None, primitive=False)`` with the
initialized variables map. Pass transported tracers so hydro and tracer
perturbations are limited together. Set ``primitive=True`` when supplying hydro
primitives and tracer mixing ratios instead of conserved variables.

The acoustic regression uses a Gaussian pulse of density amplitude ``1e-4``
on 128 cells with HLLC and RK3. The recorded reflected characteristic amplitude
fractions (relative to the initial outgoing amplitude) are:

============  ==================  ==================
Scheme        outflow             extrapolation
============  ==================  ==================
PLM           2.38333e-5          7.74746e-7
WENO5         2.92124e-5          9.64716e-6
============  ==================  ==================

Both orientations give the same values to the shown precision. These uniform
1D cases verify the 5% reflection bound; they do not demonstrate an improvement
over extrapolation. The test prints fresh measurements on each run.
