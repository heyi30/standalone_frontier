"""Tests for HabitatGSSimulator.

These tests monkeypatch ``habitat_sim`` and ``quaternion`` so they do not
require the real Habitat-GS native extension to be built or importable in the
test runner.
"""

from __future__ import annotations

import math
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from i2o2i_nav.common.types import ControlCommand, ControlMode, Pose
from i2o2i_nav.sim.factory import create_simulator
from i2o2i_nav.sim.habitat_gs_env import HabitatGSSimulator


class _FakeQuaternion:
    def __init__(self, w, x, y, z):
        self.w = w
        self.x = x
        self.y = y
        self.z = z


def _make_fake_habitat_sim_module():
    """Return a fake habitat_sim module with minimal API surface."""
    mod = MagicMock()

    class FakeAgentState:
        def __init__(self):
            self.position = np.array([0.0, 0.2, 0.0], dtype=np.float32)
            self.rotation = _FakeQuaternion(1, 0, 0, 0)

    class FakeAgent:
        def __init__(self):
            self._state = FakeAgentState()

        def get_state(self):
            return self._state

        def set_state(self, state):
            self._state = state

    class FakePathFinder:
        def __init__(self):
            self.is_loaded = True

        def is_navigable(self, point):
            return True

        def snap_point(self, point):
            return np.array(point, dtype=np.float32)

        def find_path(self, path):
            path.geodesic_distance = 1.23
            return True

    class FakeSimulator:
        def __init__(self, cfg):
            self.pathfinder = FakePathFinder()
            self._agent = FakeAgent()
            self._step_count = 0
            self._collided = False

        def get_agent(self, agent_id):
            return self._agent

        def get_sensor_observations(self):
            return {
                "color_sensor": np.full((480, 640, 3), 42, dtype=np.uint8),
                "depth_sensor": np.full((480, 640), 1.5, dtype=np.float32),
            }

        def step(self, action):
            self._step_count += 1
            self._collided = action == "move_forward"
            return self.get_sensor_observations()

        def make_greedy_follower(self, agent_id, goal_radius=None):
            follower = MagicMock()
            follower.next_action_along = MagicMock(side_effect=["move_forward", None])
            return follower

        def close(self):
            pass

        @property
        def previous_step_collided(self):
            return self._collided

    mod.Simulator = FakeSimulator
    mod.AgentState = FakeAgentState
    mod.ShortestPath = MagicMock()

    settings = MagicMock()
    settings.default_sim_settings = {
        "scene": "",
        "scene_dataset_config_file": "default",
        "default_agent_navmesh": False,
        "enable_physics": False,
        "seed": 0,
        "width": 640,
        "height": 480,
        "hfov": 90,
        "color_sensor": True,
        "depth_sensor": False,
        "semantic_sensor": False,
    }

    def _make_cfg(s):
        cfg = MagicMock()
        agent = MagicMock()
        agent.sensor_specifications = []
        cfg.agents = [agent]
        cfg.settings = s
        return cfg

    settings.make_cfg = MagicMock(side_effect=_make_cfg)
    mod.utils.settings = settings

    return mod


@pytest.fixture
def patch_habitat():
    """Patch habitat_sim, habitat_sim.utils, and quaternion modules."""
    fake_mod = _make_fake_habitat_sim_module()
    fake_quaternion_mod = MagicMock()
    fake_quaternion_mod.quaternion = _FakeQuaternion
    modules = {
        "habitat_sim": fake_mod,
        "habitat_sim.utils": fake_mod.utils,
        "habitat_sim.utils.settings": fake_mod.utils.settings,
        "quaternion": fake_quaternion_mod,
    }
    with patch.dict("sys.modules", modules):
        yield fake_mod


@pytest.fixture
def base_config() -> Dict[str, Any]:
    return {
        "backend": "habitat_gs",
        "scene": {
            "scene": "/path/to/scene.gs.ply",
            "scene_dataset_config_file": "/path/to/dataset.json",
            "navmesh_path": None,
            "default_agent_navmesh": False,
            "enable_physics": False,
            "seed": 0,
        },
        "sensor": {
            "color_sensor": True,
            "depth_sensor": True,
            "semantic_sensor": False,
            "width": 640,
            "height": 480,
            "hfov": 90,
        },
        "agent": {"agent_id": 0, "height_y": 0.2, "snap_to_navmesh_on_reset": True},
        "control": {
            "discrete": True,
            "turn_threshold_radps": 0.1,
            "forward_action": "move_forward",
            "turn_left_action": "turn_left",
            "turn_right_action": "turn_right",
            "velocity_step_count": 1,
            "waypoint_max_steps": 8,
            "waypoint_goal_radius": 0.25,
        },
        "region_hints": {"domain": "indoor", "building": "source", "floor": "1F", "place": "lobby"},
        "region_overlays": [],
    }


def test_factory_creates_habitat_gs_backend(base_config, patch_habitat):
    sim = create_simulator(base_config)
    assert isinstance(sim, HabitatGSSimulator)


def test_factory_unsupported_backend_raises():
    with pytest.raises(ValueError, match="Unsupported simulator backend"):
        create_simulator({"backend": "unknown"})


def test_reset_builds_simulator_and_returns_observation(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    obs = sim.reset({"start_pose": {"x": 1.0, "y": 2.0, "z": 0.3, "yaw": 0.0}})
    assert obs.rgb_front.shape == (480, 640, 3)
    assert obs.metadata["simulator_kind"] == "habitat_gs"
    assert obs.metadata["navmesh_loaded"] is True
    # I2O2I (x=1, y=2, z=0.3) -> Habitat position (-2, 0.3, -1)
    agent_state = sim._sim.get_agent(0)._state
    assert pytest.approx(float(agent_state.position[0])) == -2.0
    assert pytest.approx(float(agent_state.position[1])) == 0.3
    assert pytest.approx(float(agent_state.position[2])) == -1.0
    sim.close()


def test_color_sensor_rgba_converted_to_rgb(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    # Replace Simulator with one returning RGBA
    class FakeSimulatorRGBA(patch_habitat.Simulator):
        def get_sensor_observations(self):
            return {"color_sensor": np.full((480, 640, 4), 128, dtype=np.uint8)}
    patch_habitat.Simulator = FakeSimulatorRGBA
    obs = sim.reset({})
    assert obs.rgb_front.shape == (480, 640, 3)
    sim.close()


def test_pose_mapping_from_habitat_position_and_quaternion(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    # Set Habitat agent position directly; I2O2I (x=front, y=left) is recovered.
    agent = sim._sim.get_agent(0)
    agent._state.position = np.array([-4.0, 0.2, -3.0], dtype=np.float32)
    pose = sim.get_pose()
    # Habitat (-4, y=0.2, -3) -> I2O2I (x=3, y=4)
    assert pytest.approx(pose.x) == 3.0
    assert pytest.approx(pose.y) == 4.0
    sim.close()


def test_stop_command_noop_refreshes_observation(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    obs = sim.step(ControlCommand.stop_cmd())
    assert obs.rgb_front.shape == (480, 640, 3)
    assert obs.step == 1
    sim.close()


def test_velocity_forward_calls_move_forward(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    sim.step(ControlCommand.velocity_cmd(v=1.0, w=0.0))
    assert sim._sim._step_count == 1
    sim.close()


def test_velocity_turn_calls_turn_action(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    sim.step(ControlCommand.velocity_cmd(v=0.0, w=1.0))
    assert sim._sim._step_count == 1
    sim.close()


def test_waypoint_uses_greedy_follower(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    sim.step(ControlCommand.waypoint_cmd(Pose(x=5.0, y=5.0, yaw=0.0)))
    assert sim._sim._step_count >= 1
    sim.close()


def test_collision_metadata_from_step(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    sim.step(ControlCommand.velocity_cmd(v=1.0, w=0.0))
    assert sim._last_collided is True
    assert sim._collision_count == 1
    assert sim.get_observation().metadata["last_collided"] is True
    sim.close()


def test_is_navigable_converts_pose_to_habitat_point(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    mock_is_navigable = MagicMock(return_value=True)
    sim._sim.pathfinder.is_navigable = mock_is_navigable
    sim.is_navigable(Pose(x=1.0, y=2.0, yaw=0.0))
    # I2O2I (x=1, y=2, z=height_y=0.2) -> Habitat (-2, 0.2, -1)
    called_point = mock_is_navigable.call_args[0][0]
    assert pytest.approx(float(called_point[0])) == -2.0
    assert pytest.approx(float(called_point[1])) == 0.2
    assert pytest.approx(float(called_point[2])) == -1.0
    sim.close()


def test_query_region_overlay_polygon_xy(base_config):
    config = dict(base_config)
    config["region_overlays"] = [
        {
            "name": "lobby",
            "domain": "indoor",
            "building": "source",
            "floor": "1F",
            "place": "lobby",
            "polygon_xy": [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]],
        }
    ]
    sim = HabitatGSSimulator(config)
    region = sim.query_region(Pose(x=2.0, y=2.0, yaw=0.0))
    assert region["place"] == "lobby"
    assert region["region_name"] == "lobby"


def test_query_region_overlay_legacy_polygon_xz(base_config):
    config = dict(base_config)
    config["region_overlays"] = [
        {
            "name": "lobby",
            "domain": "indoor",
            "building": "source",
            "floor": "1F",
            "place": "lobby",
            "polygon_xz": [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]],
        }
    ]
    sim = HabitatGSSimulator(config)
    region = sim.query_region(Pose(x=2.0, y=2.0, yaw=0.0))
    assert region["place"] == "lobby"


def test_close_releases_simulator(base_config, patch_habitat):
    sim = HabitatGSSimulator(base_config)
    sim.reset({})
    sim.close()
    assert sim._sim is None


def test_coordinate_conversion_helpers():
    from i2o2i_nav.sim.habitat_gs_env import (
        _habitat_xyz_to_i2o2i,
        _i2o2i_pose_to_habitat,
        _i2o2i_xyz_to_habitat,
    )

    # I2O2I (x=front, y=left, z=up) -> Habitat (x=right, y=up, z=back)
    assert _i2o2i_xyz_to_habitat(1.0, 0.0, 0.2) == (0.0, 0.2, -1.0)
    assert _i2o2i_xyz_to_habitat(0.0, 1.0, 0.2) == (-1.0, 0.2, 0.0)
    assert _i2o2i_xyz_to_habitat(0.0, 0.0, 1.5) == (0.0, 1.5, 0.0)

    # Habitat -> I2O2I
    assert _habitat_xyz_to_i2o2i(2.0, 0.2, -3.0) == (3.0, -2.0, 0.2)

    # Pose round-trip (2D navigation case)
    pose_in = Pose(x=3.0, y=4.0, yaw=0.7)
    position, rotation = _i2o2i_pose_to_habitat(pose_in, height_y=0.5)
    assert pytest.approx(position[0]) == -4.0
    assert pytest.approx(position[1]) == 0.5
    assert pytest.approx(position[2]) == -3.0


def test_yaw_quaternion_round_trip():
    from i2o2i_nav.sim.habitat_gs_env import _quat_wxyz_to_yaw, _yaw_to_quat_wxyz

    for yaw in [0.0, 0.5, -1.2, math.pi, -math.pi / 2]:
        q = _yaw_to_quat_wxyz(yaw)
        recovered = _quat_wxyz_to_yaw(q)
        assert pytest.approx(recovered, abs=1e-6) == yaw


def test_multiview_observation_when_single_view_false(base_config, patch_habitat):
    config = dict(base_config)
    config["sensor"] = dict(config["sensor"])
    config["sensor"]["single_view"] = False
    sim = HabitatGSSimulator(config)
    obs = sim.reset({"start_pose": {"x": 1.0, "y": 2.0, "z": 0.3, "yaw": 0.0}})
    rgb_views = obs.metadata.get("rgb_views", {})
    assert set(rgb_views.keys()) == {"front", "left", "right"}
    for view in rgb_views.values():
        assert view.shape == (480, 640, 3)
    sim.close()


def test_distance_to_goal_named_goal(base_config, patch_habitat):
    config = dict(base_config)
    config["scene"] = dict(config["scene"])
    config["scene"]["goals"] = {"outdoor_exit": {"x": 5.0, "y": 5.0}}
    sim = HabitatGSSimulator(config)
    sim.reset({"start_pose": {"x": 1.0, "y": 2.0, "z": 0.3, "yaw": 0.0}})
    dist = sim.distance_to_goal("outdoor_exit")
    # Fake pathfinder always returns geodesic_distance=1.23
    assert pytest.approx(dist) == 1.23
    sim.close()
