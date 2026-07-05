"""UniNaVid HTTP skill adapter."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List

import numpy as np
import requests

from i2o2i_nav.common.image_utils import image_to_base64
from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import Pose, PolicyRequest, PolicyResponse
from i2o2i_nav.policy.base import BasePolicy


def _arrive_prob(raw: Any) -> float:
    """Normalize arrive_pred to [0, 1], applying sigmoid if needed."""
    if raw is None:
        return 0.0
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    value = float(arr[-1])
    if 0.0 <= value <= 1.0:
        return value
    return 1.0 / (1.0 + math.exp(-value))


class UniNaVidPolicy(BasePolicy):
    """Adapter for UniNaVid HTTP server."""

    name = "uninavid"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.server_url = config.get("server_url", "http://127.0.0.1:8020").rstrip("/")
        self.timeout = float(config.get("timeout_sec", 30.0))
        self.temperature = float(config.get("temperature", 0.5))
        self.reset_on_episode = bool(config.get("reset_on_episode", True))
        self.image_width = int(config.get("image_width", 224))
        self.image_height = int(config.get("image_height", 224))
        self.stop_threshold = float(config.get("stop_threshold", 0.5))
        self.forward_mps = float(config.get("forward_mps", 5.0))
        self.turn_radps = float(config.get("turn_radps", 5.236))
        self.controller_hz = float(config.get("controller_hz", 10.0))
        self.logger = get_logger("skill.uninavid")

    def reset(self) -> None:
        if self.reset_on_episode:
            try:
                resp = requests.post(f"{self.server_url}/reset", timeout=self.timeout)
                resp.raise_for_status()
            except Exception as exc:
                self.logger.warning(f"UniNaVid /reset failed: {exc}")

    def act(self, request: PolicyRequest) -> PolicyResponse:
        if request.observation is None:
            return PolicyResponse(service_error="missing observation")

        pose = request.observation.pose
        phase = ""
        if request.location_state is not None:
            phase = request.location_state.workflow_phase.value

        # Indoor exit phase should not receive target_xy; it is a pure exit-finding task.
        target_xy = None
        if phase != "indoor_exit":
            target_xy = list(request.target_xy) if request.target_xy is not None else None

        payload: Dict[str, Any] = {
            "image": image_to_base64(
                request.observation.rgb_front,
                max_size=max(self.image_width, self.image_height),
            ),
            "instruction": request.instruction or self.config.get("default_instruction", "go forward"),
            "phase": phase,
            "target_xy": target_xy,
            "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw},
        }
        if self.temperature is not None and self.config.get("send_temperature", False):
            payload["temperature"] = self.temperature

        t0 = time.time()
        try:
            resp = requests.post(f"{self.server_url}/predict", json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError as exc:
            return PolicyResponse(service_error=f"connection_error: {exc}", latency_sec=time.time() - t0)
        except requests.exceptions.Timeout:
            return PolicyResponse(service_error="timeout", latency_sec=time.time() - t0)
        except Exception as exc:
            return PolicyResponse(service_error=f"request_error: {exc}", latency_sec=time.time() - t0)

        latency = time.time() - t0
        model_output = data.get("model_output", {})
        actions = model_output.get("actions", [])
        if isinstance(actions, str):
            actions = actions.split()
        arrive_pred = _arrive_prob(model_output.get("arrive_pred"))
        raw_text = str(model_output.get("raw_text", " ".join(actions)))

        magnitudes = [self._action_magnitude(a) for a in actions]

        return PolicyResponse(
            action_commands=actions,
            action_magnitudes=magnitudes,
            stop="stop" in [a.lower() for a in actions] or arrive_pred > self.stop_threshold,
            arrive_pred=arrive_pred,
            reason=f"actions={actions}",
            latency_sec=latency,
            raw_output=data,
            metadata={
                "history_size": data.get("history_size"),
                "temperature": self.temperature,
                "server_url": self.server_url,
                "input_instruction": request.instruction,
                "input_phase": phase,
                "input_target_xy": target_xy,
                "input_pose": pose.to_dict(),
                "raw_arrive_pred": model_output.get("arrive_pred"),
                "raw_actions": actions,
                "raw_text": raw_text,
                "stop_threshold": self.stop_threshold,
                "controller_hz": self.controller_hz,
                "forward_mps": self.forward_mps,
                "turn_radps": self.turn_radps,
            },
        )

    def _action_magnitude(self, action: str) -> float:
        """Return the physical magnitude of a discrete action in meters/radians."""
        cmd = action.lower().strip()
        dt = 1.0 / max(self.controller_hz, 1e-6)
        if cmd in ("forward", "backward"):
            return self.forward_mps * dt
        if cmd in ("left", "right"):
            return self.turn_radps * dt
        return 0.0

    def health(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.server_url}/health", timeout=5.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def close(self) -> None:
        pass
