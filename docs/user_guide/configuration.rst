Configuration
=============

Snapy simulations are configured using YAML files that specify mesh parameters, time integration settings, physical models, and output options.

Basic Configuration
-------------------

A minimal configuration file looks like this:

.. code-block:: yaml

    mesh:
      nx1: 100        # Grid points in x1 direction
      nx2: 100        # Grid points in x2 direction
      nx3: 1          # Grid points in x3 direction (1 for 2D)
      x1min: 0.0      # Domain minimum in x1
      x1max: 1.0      # Domain maximum in x1
      x2min: 0.0      # Domain minimum in x2
      x2max: 1.0      # Domain maximum in x2

    time:
      cfl: 0.8        # CFL number for time step control
      tlim: 1.0       # Simulation end time

    hydro:
      gamma: 1.4      # Adiabatic index
      riemann: hllc   # Riemann solver type

    output:
      dt: 0.1         # Output interval

Mesh Configuration
------------------

The mesh section defines the computational domain:

.. code-block:: yaml

    mesh:
      # Grid dimensions
      nx1: 100
      nx2: 100
      nx3: 50

      # Domain extent
      x1min: 0.0
      x1max: 10.0
      x2min: 0.0
      x2max: 10.0
      x3min: 0.0
      x3max: 5.0

      # Boundary conditions
      bc_x1: periodic
      bc_x2: periodic
      bc_x3: outflow

Coordinate Systems
~~~~~~~~~~~~~~~~~~

Snapy supports multiple coordinate systems:

* **Cartesian**: Standard rectangular coordinates
* **Cylindrical**: (r, θ, z) coordinates
* **Spherical**: (r, θ, φ) coordinates

.. code-block:: yaml

    coordinate:
      type: cartesian  # or cylindrical, spherical

Time Integration
----------------

Configure time stepping and integration schemes:

.. code-block:: yaml

    time:
      cfl: 0.8              # CFL number (0 < CFL < 1)
      tlim: 100.0           # Simulation end time
      nlim: 10000           # Maximum number of steps
      integrator: rk3       # Integration scheme (rk2, rk3, rk4)

Hydrodynamics
-------------

Hydrodynamic solver configuration:

.. code-block:: yaml

    hydro:
      # Equation of state
      gamma: 1.4            # Adiabatic index
      eos: ideal            # EOS type (ideal, real)

      # Riemann solver
      riemann: hllc         # Solver type (hllc, roe, hll)

      # Reconstruction
      reconstruction: plm    # Scheme (plm, ppm, weno)

      # Flux calculation
      disable_flux_x1: false
      disable_flux_x2: false
      disable_flux_x3: false

Physical Forcing
----------------

Set constant gravity and rotation under ``forcing``. Vertical gravity uses
the mass flux through cell faces to compute its work in the energy equation.

.. code-block:: yaml

    forcing:
      const-gravity:
        grav1: -9.81        # Downward acceleration along x1
      coriolis:
        omega1: 7.27e-5     # Rotation about x1 (rad/s)

When migrating older decks, delete ``gravity-work`` and ``gravity-work-fixer``
from ``const-gravity``. Both are rejected as unknown keys.

Add constant isotropic viscosity and heat conduction on a Cartesian mesh:

.. code-block:: yaml

    forcing:
      diffusion:
        nu_iso: 0.0         # Kinematic viscosity, or dynamic viscosity mu if dynamic
        kappa_iso: 0.0      # Thermal diffusivity (length^2 / time), or conductivity k if dynamic
        dynamic: false      # Read the two above as DYNAMIC coefficients
        nu_scale_x1:        # optional x1 profile multiplying nu_iso
          x1: [0., 5.e4, 1.e5]
          scale: [1., 10., 100.]
        kappa_scale_x1:     # optional x1 profile multiplying kappa_iso
          x1: [0., 1.e5]
          scale: [1., 10.]

Diffusion is integrated explicitly and contributes a parabolic time-step
limit, which uses the largest scale of each profile. Curved coordinates and
anisotropic coefficients are not supported.

``nu_scale_x1`` and ``kappa_scale_x1`` multiply the kinematic coefficients by
a profile in the x1 coordinate: a table of x1 knots (strictly increasing, at
least two) and scale values (finite, strictly positive), linear between knots
and held beyond the ends, interpolated onto each block's cell centres. The
table works with any number of blocks along x1. A profile is refused with
``dynamic: true``. From Python the same table is the ``(2, n)`` tensor
``nu_scale_x1_table``; a per-cell tensor ``nu_scale_x1`` (one value per x1
cell of the block, ghosts included) is accepted only when a single block
spans x1. Either must be set before the MeshBlock is built.

With ``dynamic: false`` (the default) the coefficients are kinematic: the
viscous flux carries the face-averaged density and heat conduction uses the
energy flux ``-rho * cv * kappa_iso * grad(T)``, where ``cv`` is the local
mixture specific heat supplied by the equation of state. An EOS without a
positive reference specific heat at constant volume cannot enable heat
conduction.

With ``dynamic: true`` the same two numbers are read as the dynamic viscosity
``mu`` and the conductivity ``k``: the fluxes are ``-mu * stress`` and
``-k * grad(T)`` with no face density, and the time-step bound uses
``mu / rho_min`` and ``k / (rho_min * cv)``.

Implicit Correction
-------------------

To treat the vertical (x1) direction implicitly, which removes its acoustic
time-step bound, set an implicit scheme under ``integration``:

.. code-block:: yaml

    integration:
      implicit-scheme: 1          # 0 none, 1 vic-partial, 9 vic-full
      implicit-advection-cfl: 1.0 # optional, > 0: advective bound in x1
      shear-cfl: 0.0              # optional, >= 0; 0 switches it off
      implicit-directions: [1]    # optional: [1], [1, 2], [1, 3] or [1, 2, 3]
      implicit-theta: 0.55        # optional, (0, 1]: theta of the x2/x3 lines
      implicit-theta-x1: 1.0      # optional, (0, 1]: theta of the x1 column

``implicit-directions`` adds horizontal line corrections (ADI) after the x1 one,
in every RK3 stage; a periodic line must lie in one block (it is solved
cyclically). Each direction's operator is theta-weighted: a stage solves
``(I + theta w2 dt J) x = du``. The horizontal theta (``implicit-theta``,
default 0.55) and the vertical one (``implicit-theta-x1``, default 1, the
correction as before) are separate. With the horizontal directions implicit,
horizontal acoustic Courant number C <= 4 is the validated range for
``implicit-theta: 0.55`` (Skamarock-Klemp linear gravity wave: at most 45 deg phase
error and at least 0.5 amplitude kept per buoyancy period on every resolved branch,
against explicit RK3 at cfl 0.9). It is not enforced: ``max_time_step`` bounds the
implicit directions by advection only, so the caller's dt sets C.

See :class:`~snapy.ImplicitOptions` for what each key does.

Chemistry and Sedimentation Substeps
------------------------------------

The chemistry step registered on a block (``MeshBlock.set_chemistry``) runs
once per step at the step's dt, as the last operation of the last RK stage.
Two opt-in keys substep it in that same slot:

.. code-block:: yaml

    chemistry:
      dt_max: 0.6484149855907781  # optional, [s], >= 0; 0 (default) = off
    sedimentation:
      split: true                 # required by subcycle
      subcycle: true              # optional, default false

``chemistry.dt_max`` runs the chemistry step ``n = ceil(dt/dt_max - 1e-12)``
times at ``dt/n`` instead of once at ``dt`` (for example ``n = 5`` and
``dt/n = 0.5763688760806917`` s at ``dt = 2.881844380403458`` s,
``dt_max = 0.6484149855907781`` s). With in-flux sedimentation (``split``
false or absent) only the chemistry is substepped; settling stays in the RK
stages.

``sedimentation.subcycle`` needs ``sedimentation.split: true`` and is refused
otherwise. The library then applies the split settling itself, interleaved
with the chemistry step: ``n x (apply_sedimentation(u, dt/n); chemistry(dt/n))``
with ``n`` from ``chemistry.dt_max`` (``n = 1`` if it is 0). The ghost cells are
refilled once before the first substep. A driver must not also call
``apply_sedimentation`` when ``subcycle`` is on.

With neither key the step is unchanged. Both keys make the chemistry slot an
eager segment (host dt) under ``integration.execution: cuda-graph``.

Output Configuration
--------------------

Control simulation output:

.. code-block:: yaml

    output:
      # Basic output settings
      dt: 0.1               # Output interval
      format: netcdf        # Output format (netcdf, hdf5)

      # Variables to output
      variables:
        - density
        - velocity
        - pressure
        - temperature

      # Output file settings
      basename: simulation
      directory: output/

Advanced Output
~~~~~~~~~~~~~~~

Configure multiple output streams:

.. code-block:: yaml

    output:
      streams:
        - id: 1
          dt: 0.1
          variables: [density, velocity, pressure]

        - id: 2
          dt: 1.0
          variables: [temperature, energy]

        - id: 3
          dt: 10.0
          variables: [diagnostics]

Loading Configuration
---------------------

Load configuration in Python:

.. code-block:: python

    import snapy

    # Load from YAML file
    options = snapy.MeshBlockOptions.from_yaml("config.yaml")

    # Create mesh block
    block = snapy.MeshBlock(options)

You can also configure individual components:

.. code-block:: python

    # Configure hydrodynamics
    hydro_opts = snapy.HydroOptions.from_yaml("config.yaml")
    hydro_opts.riemann().type("hllc")
    hydro_opts.eos().gamma(1.4)

    # Configure EOS separately
    eos_opts = snapy.EquationOfStateOptions()
    eos_opts.type("ideal")
    eos_opts.gamma(1.4)
    hydro_opts.eos(eos_opts)


Vertical implicit correction with embedded boundaries
-----------------------------------------------------

For a static Cartesian embedded boundary, set ``integration.implicit-scheme``
to ``1`` for the three-variable vertical implicit correction or ``9`` for
the five-variable correction. Supply the cut-cell geometry before initialization.
The vertical direction must have reflecting lower and upper boundaries and
must fit on one block. Use HLLC or LMARS. For the Cartesian gravity
configuration described in :doc:`../api/boundary` (ideal-gas, ideal-moist or
moist-mixture), both schemes accept constant vertical gravity. The implicit solve uses the fluid centroid and
open-face heights to compute the gravitational work of the mass it moves.
For the Agnesi mountain-wave example, set ``x1-outer: reflecting`` under
``boundary-condition.external`` and select the scheme under ``integration``.

The column solve uses each open horizontal face area and the fluid volume in
each cell. A closed face divides the column into independent fluid segments.
At a stationary slip facet the wall Riemann pressure contributes momentum
along the outward facet area vector. Its linearization freezes the wall
reconstruction offsets, mixture composition, and heat-capacity ratio during
the stage. The wall transfers zero mass and energy. The partial scheme
applies the transverse wall impulse to the two momenta outside its solve.
Weighted state redistribution acts once on the combined explicit and implicit
transport increment before the Runge--Kutta update.
