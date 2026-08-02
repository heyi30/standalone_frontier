"""Tests for SocialNav HTTP adapter."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from i2o2i_nav.common.types import Observation, Pose, PolicyRequest
from i2o2i_nav.policy.adapters.socialnav import SocialNavPolicy


@pytest.fixture
def rgb() -> np.ndarray:
    return np.full((224, 224, 3), 128, dtype=np.uint8)


def test_socialnav_adapter_waypoints(rgb):
    skill = SocialNavPolicy({"server_url": "http://localhost:8000", "timeout_sec": 5.0, "step_scale": 0.3})

    fake_response = {
        "history_size": 3,
        "model_output": {
            "waypoints_ego": [[0.5, 0.0], [0.1, 1.0]],
            "arrive_pred": [0.2],
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp) as post_mock:
        request = PolicyRequest(
            instruction="follow route",
            observation=Observation(rgb_front=rgb, pose=Pose(1.0, 2.0, 0.0), step=0),
            target_xy=(2.0, 2.0),
        )
        response = skill.act(request)

    assert response.ok
    assert len(response.waypoint_plan) == 2
    # Server returns [left, forward]. yaw=0, forward is +x, left is +y.
    # First waypoint [0.5, 0.0] -> left=0.5, forward=0.0 -> world (1.0, 2.5)
    assert response.waypoint_plan[0].x == pytest.approx(1.0)
    assert response.waypoint_plan[0].y == pytest.approx(2.5)
    assert post_mock.called
    payload = post_mock.call_args.kwargs["json"]
    assert payload["pose"]["x"] == 1.0
    assert payload["target"]["x"] == 2.0
    assert payload["step_scale"] == 0.3


def test_socialnav_adapter_arrive_stop(rgb):
    skill = SocialNavPolicy({"server_url": "http://localhost:8000", "timeout_sec": 5.0})

    fake_response = {
        "history_size": 5,
        "model_output": {
            "waypoints_ego": [[0.0, 0.0]],
            "arrive_pred": [0.9],
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp):
        request = PolicyRequest(
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, math.pi / 2), step=0),
            target_xy=(0.0, 1.0),
        )
        response = skill.act(request)

    assert response.stop is True
    assert response.arrive_pred == pytest.approx(0.9)


def test_socialnav_adapter_final_goal_distance_stop(rgb):
    skill = SocialNavPolicy(
        {
            "server_url": "http://localhost:8000",
            "timeout_sec": 5.0,
            "final_goal_stop_distance_m": 5.0,
        }
    )

    fake_response = {
        "history_size": 5,
        "model_output": {
            "waypoints_ego": [[0.0, 1.0]],
            "arrive_pred": [0.1],
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp):
        request = PolicyRequest(
            observation=Observation(rgb_front=rgb, pose=Pose(0.0, 0.0, 0.0), step=0),
            target_xy=(3.0, 4.0),
        )
        response = skill.act(request)

    assert response.stop is True
    assert response.arrive_pred == pytest.approx(0.1)
    assert response.metadata["final_goal_distance_m"] == pytest.approx(5.0)
    assert response.metadata["final_goal_distance_stop"] is True


def test_socialnav_adapter_missing_target(rgb):
    skill = SocialNavPolicy({"server_url": "http://localhost:8000"})
    request = PolicyRequest(observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0))
    response = skill.act(request)
    assert not response.ok
    assert "missing target_xy" in response.service_error
