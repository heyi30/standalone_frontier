"""Tests for the local controller and its strategies."""

from __future__ import annotations

import pytest

from i2o2i_nav.common.types import ControlCommand, ControlMode, Pose, PolicyResponse
from i2o2i_nav.control.local_controller import LocalController


def test_waypoint_command_emitted_for_waypoint_plan():
    ctrl = LocalController({})
    target = Pose(x=1.0, y=2.0, yaw=0.5)
    response = PolicyResponse(waypoint_plan=[target])
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.WAYPOINT
    assert cmd.target_pose == target


def test_stop_is_not_task_success():
    """ControlCommand.stop is only a motion stop; success is decided elsewhere."""
    ctrl = LocalController({})
    response = PolicyResponse(stop=True)
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.STOP
    assert cmd.stop is True


def test_service_error_returns_stop():
    ctrl = LocalController({})
    response = PolicyResponse(service_error="connection refused")
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.STOP
    assert cmd.stop is True


def test_waypoint_takes_priority_over_actions():
    ctrl = LocalController({})
    target = Pose(x=1.0, y=0.0, yaw=0.0)
    response = PolicyResponse(
        waypoint_plan=[target],
        action_commands=["forward"],
    )
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.WAYPOINT
    assert cmd.target_pose == target


def test_legacy_discrete_actions_map_to_velocity():
    ctrl = LocalController({"linear_speed": 1.0, "angular_speed": 0.5, "turn_sign": 1.0})

    forward = ctrl.update(PolicyResponse(action_commands=["forward"]))
    assert forward.mode == ControlMode.VELOCITY
    assert forward.v == pytest.approx(1.0)
    assert forward.w == pytest.approx(0.0)

    left = ctrl.update(PolicyResponse(action_commands=["left"]))
    assert left.mode == ControlMode.VELOCITY
    assert left.w == pytest.approx(0.5)

    right = ctrl.update(PolicyResponse(action_commands=["right"]))
    assert right.mode == ControlMode.VELOCITY
    assert right.w == pytest.approx(-0.5)

    backward = ctrl.update(PolicyResponse(action_commands=["backward"]))
    assert backward.mode == ControlMode.VELOCITY
    assert backward.v == pytest.approx(-1.0)


def test_explicit_physical_magnitude_maps_to_velocity():
    ctrl = LocalController({
        "control_dt_sec": 0.1,
        "max_linear_speed": 10.0,
        "max_angular_speed": 10.0,
    })
    response = PolicyResponse(action_commands=["forward"], action_magnitudes=[0.5])
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.VELOCITY
    assert cmd.v == pytest.approx(5.0)
    assert cmd.w == pytest.approx(0.0)


def test_explicit_physical_magnitude_for_rotation():
    ctrl = LocalController({
        "control_dt_sec": 0.1,
        "turn_sign": -1.0,
        "max_linear_speed": 10.0,
        "max_angular_speed": 10.0,
    })
    response = PolicyResponse(action_commands=["left"], action_magnitudes=[0.3])
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.VELOCITY
    assert cmd.w == pytest.approx(-3.0)


def test_physical_magnitude_clipped_by_max_speed():
    ctrl = LocalController({
        "control_dt_sec": 0.1,
        "max_linear_speed": 2.0,
        "max_angular_speed": 1.0,
    })
    forward = ctrl.update(PolicyResponse(action_commands=["forward"], action_magnitudes=[0.5]))
    assert forward.v == pytest.approx(2.0)

    left = ctrl.update(PolicyResponse(action_commands=["left"], action_magnitudes=[0.3]))
    assert left.w == pytest.approx(1.0)


def test_mismatched_magnitude_length_falls_back_to_legacy():
    ctrl = LocalController({"linear_speed": 1.0, "angular_speed": 0.5})
    response = PolicyResponse(action_commands=["forward", "left"], action_magnitudes=[0.5])
    cmd = ctrl.update(response)
    assert cmd.mode == ControlMode.VELOCITY
    # Legacy mapping because magnitude length != command length.
    assert cmd.v == pytest.approx(1.0)


def test_unknown_discrete_action_returns_stop():
    ctrl = LocalController({})
    cmd = ctrl.update(PolicyResponse(action_commands=["jump"]))
    assert cmd.mode == ControlMode.STOP
