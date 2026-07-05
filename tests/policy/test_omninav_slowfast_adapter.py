"""Tests for OmniNav slow-fast HTTP adapter."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from i2o2i_nav.common.types import Observation, Pose, PolicyRequest
from i2o2i_nav.policy.adapters.omninav_slowfast import (
    OmniNavSlowFastPolicy,
    right_forward_to_global,
)
from i2o2i_nav.policy.registry import create_policy, list_skills


@pytest.fixture
def rgb() -> np.ndarray:
    return np.full((64, 64, 3), 128, dtype=np.uint8)


def _mock_json_response(data: dict) -> MagicMock:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = data
    return response


def test_right_forward_to_global_uses_project_pose_convention():
    target = right_forward_to_global([0.4, 1.5], Pose(1.0, 2.0, 0.0))
    assert target.x == pytest.approx(2.5)
    assert target.y == pytest.approx(1.6)
    assert target.yaw == pytest.approx(math.atan2(-0.4, 1.5))


def test_predict_pose_payload_and_last_fast_waypoint(rgb):
    skill = OmniNavSlowFastPolicy(
        {
            "server_url": "http://localhost:8020",
            "timeout_sec": 5.0,
            "health_on_reset": False,
            "instruction": "Navigate to the door.",
            "object_category": "door",
            "meters_per_pixel": 0.1,
            "width": 100,
            "height": 80,
            "origin_x": 0.0,
            "origin_y": 0.0,
        }
    )
    skill._service_info = {"status": "ok"}
    fake_response = {
        "slow": {
            "selected_frontier_index": 0,
            "target_local_xz": [0.5, 2.0],
            "is_final_decision": True,
        },
        "fast": {
            "waypoints_ego_meters": [[0.2, 0.8], [0.4, 1.5]],
            "arrive_pred": [0.0],
        },
        "frontiers": [{"id": "f0", "local_xz": [0.5, 2.0]}],
    }

    with patch("requests.post", return_value=_mock_json_response(fake_response)) as post_mock:
        response = skill.predict_pose(
            frontiers=[{"id": "f0", "local_xz": [0.5, 2.0]}],
            current_pose=Pose(1.0, 2.0, 0.0),
            rgb_front=rgb,
            rgb_left=rgb,
            rgb_back=rgb,
            rgb_right=rgb,
            map_metadata={"agent_yaw": 0.0},
        )

    assert response.ok
    assert response.stop is True
    assert len(response.waypoint_plan) == 1
    assert response.waypoint_plan[0].x == pytest.approx(2.5)
    assert response.waypoint_plan[0].y == pytest.approx(1.6)

    payload = post_mock.call_args.kwargs["json"]
    assert payload["instruction"] == "Navigate to the door."
    assert payload["object_category"] == "door"
    assert payload["meters_per_pixel"] == pytest.approx(0.1)
    assert payload["agent_pixel"] == [20.0, 60.0]
    assert payload["agent_yaw"] == pytest.approx(0.0)
    assert payload["frontiers"] == [{"id": "f0", "local_xz": [0.5, 2.0]}]
    assert set(payload["images"].keys()) == {"front", "left", "back", "right"}


def test_act_reads_frontiers_and_views_from_request_metadata(rgb):
    skill = OmniNavSlowFastPolicy({"server_url": "http://localhost:8020", "timeout_sec": 5.0})
    skill._service_info = {"status": "ok"}
    fake_response = {
        "slow": {"is_final_decision": False, "selected_frontier_index": 0, "target_local_xz": [0.0, 1.0]},
        "fast": {"waypoints_ego_meters": [[0.0, 1.0]], "arrive_pred": [0.0]},
    }

    with patch("requests.post", return_value=_mock_json_response(fake_response)) as post_mock:
        response = skill.act(
            PolicyRequest(
                instruction="Navigate to the door.",
                observation=Observation(
                    rgb_front=rgb,
                    pose=Pose(0.0, 0.0, 0.0),
                    metadata={
                        "rgb_views": {
                            "front": rgb,
                            "left": rgb,
                            "back": rgb,
                            "right": rgb,
                        },
                        "frontier": {
                            "meters_per_pixel": 0.1,
                            "agent_pixel": [10, 20],
                            "agent_yaw": 1.23,
                            "frontiers": [{"id": "f0", "local_xz": [0.0, 1.0]}],
                        },
                    },
                ),
            )
        )

    assert response.ok
    assert response.stop is False
    assert response.waypoint_plan[0].x == pytest.approx(1.0)
    assert response.waypoint_plan[0].y == pytest.approx(0.0)
    payload = post_mock.call_args.kwargs["json"]
    assert payload["agent_pixel"] == [10.0, 20.0]
    assert payload["agent_yaw"] == pytest.approx(1.23)
    assert payload["frontiers"] == [{"id": "f0", "local_xz": [0.0, 1.0]}]


def test_reset_calls_health_and_empty_json_body():
    skill = OmniNavSlowFastPolicy({"server_url": "http://localhost:8020", "timeout_sec": 5.0})

    with (
        patch("requests.get", return_value=_mock_json_response({"status": "ok"})) as get_mock,
        patch("requests.post", return_value=_mock_json_response({"reset": True})) as post_mock,
    ):
        skill.reset()

    get_mock.assert_called_once_with("http://localhost:8020/health", timeout=5.0)
    post_mock.assert_called_once_with("http://localhost:8020/reset", json={}, timeout=5.0)


def test_registry_exposes_omninav_slowfast():
    assert "omninav_slowfast" in list_skills()
    skill = create_policy("omninav_slowfast", {"server_url": "http://localhost:8020"})
    assert isinstance(skill, OmniNavSlowFastPolicy)
