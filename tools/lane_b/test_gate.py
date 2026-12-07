"""CPU checks for the lane B face stencil. Run with pytest."""
import ctypes
import os

import numpy as np
import pytest


@pytest.fixture(scope="session")
def native():
    lib = ctypes.CDLL(os.environ["LANE_B_LIBRARY"])
    double_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.lane_b_rest.argtypes = [double_array]
    lib.lane_b_rest.restype = None
    lib.lane_b_stencil.argtypes = [double_array]
    lib.lane_b_stencil.restype = None
    return lib


def test_rest_mass_independent_face_inputs(native):
    actual = np.empty(4)
    native.lane_b_rest(actual)
    rho, sound = 1.25, 2.0
    expected = np.array([rho / 2, rho / 2, 1 / (2 * sound), -1 / (2 * sound)])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    print("rest mass [duL,duR,dpL,dpR]:", actual, "expected:", expected)


def test_frozen_acoustic_symbol(native):
    from symbol import run

    stencil = np.empty((2, 7))
    native.lane_b_stencil(stencil)
    run(stencil)


def test_frozen_acoustic_full_k_upwind5(native):
    from symbol import assert_upwind5_symbol

    stencil = np.empty((2, 7))
    native.lane_b_stencil(stencil)
    assert_upwind5_symbol(stencil)


def test_windy_moist_fan_and_floor(native):
    floor = np.empty(6)
    native.lane_b_floor.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")]
    native.lane_b_floor.restype = None
    native.lane_b_floor(floor)
    np.testing.assert_array_equal(floor, [1e-10, 0., 0., 0., 0., 0.])

    values = np.empty(13)
    native.lane_b_windy.argtypes = native.lane_b_floor.argtypes
    native.lane_b_windy.restype = None
    native.lane_b_windy(values)
    gap = np.max(abs(values[:6] - values[6:12]))
    print(f"windy moist face: clamped row derivative=0, max frozen/FD gap={gap:.12g},"
          f" primal HLLC gap={values[12]:.12g}")
    np.testing.assert_allclose(values[:6], values[6:12], rtol=0, atol=5e-10)
    assert values[12] == 0.


def test_zero_velocity_weno_full_fd_is_direction_dependent(native):
    native.lane_b_zero_scale_fd.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ]
    native.lane_b_zero_scale_fd.restype = None
    gaps = np.empty(2)
    native.lane_b_zero_scale_fd(gaps)
    print("full scaled-WENO centered FD additivity gaps at zero velocity",
          f"(eps 1e-5, 1e-6): {gaps[0]:.12g}, {gaps[1]:.12g}")
    assert min(abs(gaps)) > 1e-4
    np.testing.assert_allclose(gaps[0], gaps[1], rtol=0, atol=1e-12)


def test_step3_budget_uses_accepted_timesteps_and_exposed_exchange():
    from step3 import measured_budget

    control = dict(simulated_seconds=100., accepted_steps=100, step_seconds=4.)
    implicit = dict(simulated_seconds=200., accepted_steps=50, step_seconds=7.,
                    action_seconds=.1, exchange_seconds=.03, rhs_seconds=1.,
                    other_seconds_per_step=.2, actions_per_step=15.,
                    k_per_stage=[3., 3., 3.])
    result = measured_budget(control, implicit)
    assert result["accepted_dt_ratio"] == 4.
    assert result["action_share_of_rhs"] == .1
    assert result["exposed_exchange_share_of_rhs"] == .03
    assert result["exposed_exchange_share_of_action"] == pytest.approx(.3)
    assert result["k_break_even_r7"] == pytest.approx(10 + 2 / 3)
    assert result["projected_speedup"] == pytest.approx(16 / 5.7)


def test_vertical_cost_can_reverse_the_horizontal_only_gate():
    from step3 import vertical_inclusive_budget

    control = dict(simulated_seconds=100., accepted_steps=100, step_seconds=4.)
    implicit = dict(simulated_seconds=200., accepted_steps=50, step_seconds=5.95,
                    rhs_per_step=4.25, rhs_seconds=1., timed_attempts=60,
                    action_seconds=.10, actions_per_step=15., exchange_seconds=.03,
                    other_seconds_per_step=.20, k_per_stage=[0., 3., 3., 3.])
    result = vertical_inclusive_budget(
        control, implicit, {"action_seconds": .12, "setup_seconds": .4})
    assert result["horizontal_only_speedup_upper_bound"] == pytest.approx(16 / 5.95)
    assert result["vertical_setup_seconds_per_accepted_step"] == pytest.approx(.48)
    assert result["vertical_inclusive_projected_step_seconds"] == pytest.approx(8.23)
    assert result["vertical_inclusive_projected_speedup"] == pytest.approx(16 / 8.23)
    assert result["vertical_inclusive_projected_speedup"] < 2
    assert result["k_break_even_r7_vertical_inclusive"] == pytest.approx(
        ((8 - 4.25 - .20 - .48) / .22 - 6) / 3)
    assert result["horizontal_exchange_share_of_combined_action"] == pytest.approx(.03 / .22)
    assert result["k_per_stage_horizontal_only_provisional"] == implicit["k_per_stage"]
