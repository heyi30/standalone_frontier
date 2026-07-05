"""Tests for UniNaVid HTTP adapter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from i2o2i_nav.common.types import Observation, Pose, PolicyRequest
from i2o2i_nav.policy.adapters.uninavid import UniNaVidPolicy


@pytest.fixture
def rgb() -> np.ndarray:
    return np.full((224, 224, 3), 128, dtype=np.uint8)


def test_uninavid_adapter_actions(rgb):
    skill = UniNaVidPolicy({"server_url": "http://localhost:8020", "timeout_sec": 5.0})

    fake_response = {
        "history_size": 1,
        "model_output": {
            "actions": ["forward", "left", "stop"],
            "arrive_pred": 0.9,
            "raw_text": "forward left stop",
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp) as post_mock:
        request = PolicyRequest(
            instruction="find the exit",
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0),
        )
        response = skill.act(request)

    assert response.ok
    assert response.action_commands == ["forward", "left", "stop"]
    assert response.stop is True
    assert response.arrive_pred == pytest.approx(0.9)
    assert post_mock.called
    payload = post_mock.call_args.kwargs["json"]
    assert payload["instruction"] == "find the exit"
    assert isinstance(payload["image"], str)


def test_uninavid_adapter_action_magnitudes(rgb):
    skill = UniNaVidPolicy({
        "server_url": "http://localhost:8020",
        "timeout_sec": 5.0,
        "controller_hz": 10.0,
        "forward_mps": 5.0,
        "turn_radps": 5.236,
    })

    fake_response = {
        "history_size": 1,
        "model_output": {
            "actions": ["forward", "left", "right", "stop"],
            "arrive_pred": 0.1,
            "raw_text": "forward left right stop",
        },
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response
    mock_resp.raise_for_status.return_value = None

    with patch("requests.post", return_value=mock_resp):
        request = PolicyRequest(
            instruction="find the exit",
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0),
        )
        response = skill.act(request)

    assert response.action_magnitudes == pytest.approx([0.5, 0.5236, 0.5236, 0.0], abs=1e-4)
    assert response.metadata.get("controller_hz") == 10.0
    assert response.metadata.get("forward_mps") == 5.0
    assert response.metadata.get("turn_radps") == 5.236


def test_uninavid_adapter_connection_error(rgb):
    skill = UniNaVidPolicy({"server_url": "http://localhost:8020", "timeout_sec": 5.0})

    with patch("requests.post", side_effect=Exception("connection refused")):
        request = PolicyRequest(
            instruction="find the exit",
            observation=Observation(rgb_front=rgb, pose=Pose(0, 0, 0), step=0),
        )
        response = skill.act(request)

    assert not response.ok
    assert response.service_error is not None
    assert "connection" in response.service_error.lower() or "request_error" in response.service_error
