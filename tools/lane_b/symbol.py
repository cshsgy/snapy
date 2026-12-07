"""Coupled ARK3(2)4L[2]SA symbol check, using the native face factors."""
import numpy as np

# SUNDIALS v7.3.0 arkode_butcher_{erk,dirk}.def, ARK324L2SA.
GAMMA = .435866521508459
B = np.array([.18764102434672383, -.595297473576955, .9717899277217721, GAMMA])
AE = np.array([
    [0, 0, 0, 0],
    [.871733043016918, 0, 0, 0],
    [.5275890119763004, .07241098802369959, 0, 0],
    [.39909600767607013, -.43755765461351944, 1.0384616469374493, 0],
])
AI = np.array([
    [0, 0, 0, 0],
    [GAMMA, GAMMA, 0, 0],
    [.25764824606642725, -.09351476757488625, GAMMA, 0],
    B,
])


def ark(z_explicit, z_implicit):
    z_explicit, z_implicit = np.broadcast_arrays(z_explicit, z_implicit)
    stage = np.empty(z_implicit.shape + (4,), dtype=np.complex128)
    for i in range(4):
        row = z_explicit[..., None] * AE[i, :i] + z_implicit[..., None] * AI[i, :i]
        stage[..., i] = ((1 + np.sum(row * stage[..., :i], axis=-1))
                         / (1 - z_implicit * AI[i, i]))
    return 1 + (z_explicit + z_implicit) * (stage @ B)


def characteristic_symbol(stencil, theta):
    wave = np.exp(1j * np.outer(np.arange(-3, 4), theta))
    # The native face response uses c=2. Divide by c to compare at unit Courant number.
    return -(stencil @ wave) * (1 - np.exp(-1j * theta)) / 2.


def assert_upwind5_symbol(stencil):
    """Check both characteristics at 4001 wavenumbers over [-π, π]."""
    theta = np.linspace(-np.pi, np.pi, 4001)
    # Independent upwind-5 divergence on offsets -3 through +2, in units of c/dx.
    right = (2 * np.exp(-3j * theta) - 15 * np.exp(-2j * theta)
             + 60 * np.exp(-1j * theta) - 20 - 30 * np.exp(1j * theta)
             + 3 * np.exp(2j * theta)) / 60
    expected = np.stack((right, right.conj()))  # left-going stencil is mirrored
    actual = characteristic_symbol(stencil, theta)
    right_error, left_error = np.max(np.abs(actual - expected), axis=1)
    print("upwind-5 full-k (4001 points on [-pi, pi]): "
          f"right max abs error={right_error:.3e}, left max abs error={left_error:.3e}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def run(stencil):
    theta = np.linspace(0, np.pi, 8193)
    full = characteristic_symbol(stencil, theta)
    # Donor (first-order upwind, upwind-1), with the left-going stencil mirrored.
    donor_upwind1 = np.array([-(1 - np.exp(-1j * theta)), np.exp(1j * theta) - 1])
    # This is the isolated, pure acoustic reference. The physical WENO
    # Nyquist symbol is dissipative and is checked by the coupled scan below.
    # Its nonzero characteristic response calibrates a test symbol z=iC.
    np.testing.assert_allclose(full[:, -1].real, -16 / 15, rtol=0, atol=1e-14)
    grid_symbol = full[:, -1] * (4j / (-16 / 15))
    benchmark = abs(1 + 4j * (B @ np.linalg.solve(np.eye(4) - 4j * AI, np.ones(4))))
    grid = abs(ark(0, grid_symbol))
    print(f"pure acoustic z=i4: frozen={grid[0]:.15f},{grid[1]:.15f}"
          f" tableau={benchmark:.15f} Nyquist={full[0, -1]:.8g}")
    assert f"{benchmark:.3f}" == "0.611"
    np.testing.assert_allclose(grid, benchmark, rtol=0, atol=5e-14)
    for c in [1.4, 2., 3., 4., 6.]:
        high = np.max(abs(ark(0, c * full)))
        donor_peak = np.max(abs(ark(c * (full - donor_upwind1), c * donor_upwind1)))
        print(f"C={c:g}: frozen max|R|={high:.9f} donor (upwind-1) max|R|={donor_peak:.9f}")
        if c <= 4:
            assert high <= 1 + 1e-6
        if c == 4:
            assert donor_peak > 1 + 1e-6

    for c in np.linspace(0., 4., 81):
        assert np.max(abs(ark(0, c * full))) <= 1 + 1e-6
