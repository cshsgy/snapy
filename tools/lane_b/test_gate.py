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


def test_step3_shares_use_one_profile_rank_and_window():
    from step3 import profile_shares

    result = profile_shares(dict(slowest_rank=3, action_seconds=.3,
                                 exchange_seconds=.09, rhs_seconds=2.))
    assert result == {
        "rank": 3,
        "horizontal_action_share_of_rhs": pytest.approx(.15),
        "exposed_exchange_share_of_horizontal_action": pytest.approx(.3),
        "exposed_exchange_share_of_rhs": pytest.approx(.045),
    }


def test_step0_requires_six_ranks_at_strict_parity():
    from validate_cuda import check_ranks

    rows = [dict(job_step=0, rank=i, device=f"cuda:{i}", passed=True,
                 action_relative_tolerance=1e-13, horizontal_relative_max=1e-13,
                 vertical_relative_max=1e-13, result_role="gate-candidate")
            for i in range(6)]
    placements = [dict(local_rank=i, gpu=dict(name="NVIDIA H100")) for i in range(6)]
    check_ranks(rows, placements)
    for direction in ("horizontal", "vertical"):
        rows[5][f"{direction}_relative_max"] = 1.01e-13
        with pytest.raises(ValueError, match="within 1e-13"):
            check_ranks(rows, placements)
        rows[5][f"{direction}_relative_max"] = 0.
    del rows[5]["vertical_relative_max"]
    with pytest.raises(ValueError, match="within 1e-13"):
        check_ranks(rows, placements)
    rows[5]["vertical_relative_max"] = 0.
    del rows[5]["job_step"]
    with pytest.raises(ValueError, match="within 1e-13"):
        check_ranks(rows, placements)


@pytest.mark.parametrize("layout", ["single-node", "six-node"])
def test_launch_plan_and_receipt_bind_topology(tmp_path, layout):
    import json
    from argparse import Namespace

    from launch import layout_identity, native_command, rank_environment, result_role
    from step3 import rank_reports
    from validate_cuda import require_validation, validation_identity

    hosts = [f"node{i}.example" for i in range(6)]
    hostfile = tmp_path / "hosts"
    hostfile.write_text("\n".join(hosts))
    binary = tmp_path / "driver"
    binary.write_bytes(b"driver")
    args = Namespace(machine="test", allocation="test", driver=binary, deck=binary,
                     layout=layout, port=29517, hostfile=None, master_addr=None)
    receipt = tmp_path / "receipt.json"
    if layout == "six-node":
        args.hostfile, args.master_addr = hostfile, hosts[0]
    launch = native_command(args, ["--profile", "true"], receipt=receipt, profile=tmp_path)
    if layout == "single-node":
        assert launch[1:6] == ["-m", "torch.distributed.run", "--standalone",
                               "--nproc-per-node=6", "--no-python"]
        assert rank_environment(layout, dict(RANK="5", WORLD_SIZE="6", LOCAL_RANK="5",
                                             LOCAL_WORLD_SIZE="6")) == (5, 5)
    else:
        assert launch[:11] == ["mpirun", "--hostfile", str(hostfile), "-np", "6",
                               "--map-by", "ppr:1:node", "--rank-by", "slot", "--bind-to", "none"]
        mpi = {f"OMPI_COMM_WORLD_{k}": v for k, v in
               dict(RANK="5", SIZE="6", LOCAL_RANK="0", LOCAL_SIZE="1").items()}
        assert rank_environment(layout, mpi) == (5, 0)
        mpi["OMPI_COMM_WORLD_LOCAL_SIZE"] = "2"
        with pytest.raises(ValueError, match="did not place ranks"):
            rank_environment(layout, mpi)
    identity = validation_identity(args)
    size = layout_identity(args)["ranks_per_node"]
    model = "NVIDIA L40S" if layout == "single-node" else "NVIDIA GH200"
    placements = [dict(rank=i, local_rank=i % size, host=hosts[i // size],
                       gpu=dict(name=model, total_memory=42)) for i in range(6)]
    rows = [dict(job_step=0, rank=i, device=f"cuda:{i % size}", passed=True,
                 action_relative_tolerance=1e-13, horizontal_relative_max=0.,
                 vertical_relative_max=0., result_role=result_role(model)) for i in range(6)]
    receipt.write_text(json.dumps(dict(identity=identity, placements=placements, ranks=rows)))
    require_validation(receipt, args)
    for row in rows:
        row["execution"] = "eager"
        (tmp_path / f"rank-{row['rank']}.json").write_text(json.dumps(row))
    assert all(row["result_role"] == result_role(model) for row in rank_reports(tmp_path, placements))
    reported_device = rows[-1]["device"]
    rows[-1]["device"] = "cuda:1" if layout == "six-node" else "cuda:0"
    (tmp_path / "rank-5.json").write_text(json.dumps(rows[-1]))
    with pytest.raises(RuntimeError, match="disagrees with the step 0"):
        rank_reports(tmp_path, placements)
    receipt.write_text(json.dumps(dict(identity=identity, placements=placements, ranks=rows)))
    with pytest.raises(ValueError, match="within 1e-13"):
        require_validation(receipt, args)
    rows[-1]["device"] = reported_device
    receipt.write_text(json.dumps(dict(identity=identity, placements=placements, ranks=rows)))
    if layout == "single-node":
        args.layout, args.hostfile, args.master_addr = "six-node", hostfile, hosts[0]
    else:
        hostfile.write_text("\n".join(hosts[:-2] + hosts[-2:][::-1]))
    with pytest.raises(ValueError, match="rerun step 0"):
        require_validation(receipt, args)


def test_l40s_screen_reports_retries_without_deciding_gate():
    from launch import result_role
    from step3 import gate_summary, retry_summary

    role = result_role("NVIDIA L40S")
    budgets = {4.: {"vertical_inclusive_projected_speedup": 2.1}}
    assert gate_summary(budgets, role) == {
        "result_role": "screen-only",
        "projected_vertical_inclusive_exceeds_2x_at_c4": True,
        "deciding_gate_exceeds_2x_at_c4": None,
    }
    assert gate_summary(budgets, result_role("NVIDIA GH200"))["deciding_gate_exceeds_2x_at_c4"]
    assert gate_summary({}, role)["projected_vertical_inclusive_exceeds_2x_at_c4"] is None
    row = dict(result_role=role, slowest_rank=3, stable=True, timed_step_proposals=10,
               timed_steps_with_retry=2, timed_retry_signals=3, redo=7,
               timed_retry_causes={"stage_positivity": 3})
    assert retry_summary(row) == dict(result_role=role, slowest_rank=3, stable=True,
                                     timed_step_proposals=10, timed_steps_with_retry=2,
                                     timed_retry_signals=3, timed_retry_fraction=.2,
                                     timed_retry_causes={"stage_positivity": 3})


def test_vertical_cost_can_reverse_the_horizontal_only_gate():
    from step3 import vertical_inclusive_budget

    control = dict(simulated_seconds=100., accepted_steps=100, step_seconds=4.)
    implicit = dict(simulated_seconds=200., accepted_steps=50, step_seconds=5.95,
                    rhs_per_step=4.25, rhs_seconds=1., timed_attempts=60,
                    action_seconds=.10, actions_per_step=15.,
                    other_seconds_per_step=.20, k_per_stage=[0., 3., 3., 3.])
    result = vertical_inclusive_budget(
        control, implicit, {"action_seconds": .12, "setup_seconds": .4})
    assert result["accepted_dt_ratio"] == 4.
    assert result["horizontal_only_speedup_upper_bound"] == pytest.approx(16 / 5.95)
    assert result["vertical_setup_seconds_per_accepted_step"] == pytest.approx(.48)
    assert result["vertical_inclusive_projected_step_seconds"] == pytest.approx(8.23)
    assert result["vertical_inclusive_projected_speedup"] == pytest.approx(16 / 8.23)
    assert result["vertical_inclusive_projected_speedup"] < 2
    assert result["k_break_even_r7_vertical_inclusive"] == pytest.approx(
        ((8 - 4.25 - .20 - .48) / .22 - 6) / 3)
    assert result["k_per_stage_horizontal_only_provisional"] == implicit["k_per_stage"]
