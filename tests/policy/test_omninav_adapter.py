"""Tests for OmniNav HTTP adapter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from i2o2i_nav.common.types import Observation, Pose, PolicyRequest
from i2o2i_nav.policy.adapters.omninav import OmniNavPolicy


@pytest.fixture
def rgb() -> np.ndarray:
    return np.full((224, 224, 3), 128, dtype=np.uint8)


def test_omninav_adapter_waypoints(rgb):
    skill = OmniNavPolicy({"server_url": "http://localhost:8010", "timeout_sec": 5.0, "waypoint_scale": 1.0})

    fake_response = {
        "model_output": {
            "arrive_pred": 0.1,
            "waypoints_ego": [[0.0, 1.0], [0.5, 2.0]],
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp) as post_mock:
        request = PolicyRequest(
            instruction="go to the goal",
            observation=Observation(
                rgb_front=rgb,
                pose=Pose(1.0, 2.0, 0.0),
                step=0,
                metadata={"rgb_views": {"left": rgb, "right": rgb}},
            ),
        )
        response = skill.act(request)

    assert response.ok
    assert len(response.waypoint_plan) == 2
    # [left, forward] -> world: forward=+x, left=+y at yaw=0.
    # First waypoint [0, 1] -> left=0, forward=1 -> world (2.0, 2.0)
    assert response.waypoint_plan[0].x == pytest.approx(2.0)
    assert response.waypoint_plan[0].y == pytest.approx(2.0)
    assert response.stop is False
    assert post_mock.called
    payload = post_mock.call_args.kwargs["json"]
    assert payload["instruction"] == "go to the goal"
    assert set(payload["images"].keys()) == {"left", "front", "right"}


def test_omninav_adapter_missing_views_fallback(rgb):
    skill = OmniNavPolicy({"server_url": "http://localhost:8010", "timeout_sec": 5.0})

    fake_response = {
        "model_output": {
            "arrive_pred": 0.2,
            "waypoints_ego": [[0.0, 0.5]],
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp) as post_mock:
        request = PolicyRequest(
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0),
        )
        response = skill.act(request)

    assert response.ok
    payload = post_mock.call_args.kwargs["json"]
    # Missing left/right should fallback to front copy.
    assert payload["images"]["left"] == payload["images"]["front"]
    assert payload["images"]["right"] == payload["images"]["front"]


def test_omninav_adapter_arrive_logit(rgb):
    skill = OmniNavPolicy({"server_url": "http://localhost:8010", "timeout_sec": 5.0})

    fake_response = {
        "model_output": {
            "arrive_pred": [2.0],  # logit -> probability
            "waypoints_ego": [[0.0, 0.0]],
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp):
        request = PolicyRequest(
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0),
        )
        response = skill.act(request)

    assert response.arrive_pred == pytest.approx(_sigmoid(2.0))
    assert response.stop is True


def test_omninav_adapter_http_error(rgb):
    skill = OmniNavPolicy({"server_url": "http://localhost:8010", "timeout_sec": 5.0})

    with patch("requests.post", side_effect=Exception("connection refused")):
        request = PolicyRequest(
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0),
        )
        response = skill.act(request)

    assert not response.ok
    assert response.service_error is not None


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))
