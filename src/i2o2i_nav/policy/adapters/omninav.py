"""OmniNav HTTP skill adapter."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import numpy as np
import requests

from i2o2i_nav.common.image_utils import image_to_base64
from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import Pose, PolicyRequest, PolicyResponse
from i2o2i_nav.policy.base import BasePolicy


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(x)))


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
    return _sigmoid(value)


def _waypoints_forward_left_to_plan(
    waypoints: Any,
    scale: float,
    max_norm: Optional[float] = None,
    recover_angles: Any = None,
    use_recover_angle: bool = False,
) -> np.ndarray:
    """Convert OmniNav model output to ego-frame [forward, left] waypoints.

    The OmniNav action_former head outputs waypoints in [left, forward] order.
    We swap to [forward, left] to match I2O2I conventions.
    """
    arr = np.asarray(waypoints, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    # Model output is [left, forward]; convert to [forward, left].
    left = arr[:, 0:1] * float(scale)
    forward = arr[:, 1:2] * float(scale)
    xy = np.concatenate([forward, left], axis=1)
    if use_recover_angle and recover_angles is not None:
        angles = np.asarray(recover_angles, dtype=np.float32).reshape(-1)
        if angles.size:
            if angles.size < xy.shape[0]:
                angles = np.pad(angles, (0, xy.shape[0] - angles.size), mode="edge")
            angles = angles[: xy.shape[0]]
            dists = np.linalg.norm(xy, axis=1)
            xy = np.stack([dists * np.cos(angles), dists * np.sin(angles)], axis=1).astype(np.float32)
    if max_norm is not None:
        limit = float(max_norm)
        if limit > 0.0:
            norms = np.linalg.norm(xy, axis=1, keepdims=True)
            scale_down = np.minimum(1.0, limit / np.maximum(norms, 1e-6))
            xy = xy * scale_down
    theta = np.zeros((xy.shape[0], 1), dtype=np.float32)
    return np.concatenate([xy, theta], axis=1)


def _ego_forward_left_to_global(ego_point: List[float], current_pose: Pose) -> Pose:
    """Convert [forward, left] ego waypoint to world Pose."""
    forward = float(ego_point[0])
    left = float(ego_point[1])
    yaw = current_pose.yaw
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    dx = cos_yaw * forward - sin_yaw * left
    dy = sin_yaw * forward + cos_yaw * left
    target_yaw = math.atan2(dy, dx)
    return Pose(x=current_pose.x + dx, y=current_pose.y + dy, yaw=target_yaw)


class OmniNavPolicy(BasePolicy):
    """Adapter for OmniNav HTTP server."""

    name = "omninav"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.server_url = config.get("server_url", "http://127.0.0.1:8010").rstrip("/")
        self.timeout = float(config.get("timeout_sec", 30.0))
        self.reset_on_episode = bool(config.get("reset_on_episode", True))
        self.image_width = int(config.get("image_width", 640))
        self.image_height = int(config.get("image_height", 480))
        self.waypoint_scale = float(config.get("waypoint_scale", 5.0))
        self.max_waypoint_norm_m = config.get("max_waypoint_norm_m")
        self.use_all_model_waypoints = bool(config.get("use_all_model_waypoints", False))
        self.use_recover_angle = bool(config.get("use_recover_angle", False))
        self.stop_threshold = float(config.get("stop_threshold", 0.5))
        self._service_info: Dict[str, Any] = {}
        self.logger = get_logger("skill.omninav")

    def reset(self) -> None:
        if self.reset_on_episode:
            try:
                requests.post(f"{self.server_url}/reset", timeout=self.timeout)
            except Exception as exc:
                self.logger.warning(f"OmniNav /reset failed: {exc}")

    def health(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.server_url}/health", timeout=5.0)
            resp.raise_for_status()
            self._service_info = resp.json()
            return self._service_info
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def act(self, request: PolicyRequest) -> PolicyResponse:
        if request.observation is None:
            return PolicyResponse(service_error="missing observation")

        pose = request.observation.pose
        rgb_views = request.observation.metadata.get("rgb_views", {})
        front = request.observation.rgb_front
        left = rgb_views.get("left", front)
        right = rgb_views.get("right", front)
        max_img = max(self.image_width, self.image_height)

        payload = {
            "instruction": request.instruction or "go to the goal",
            "images": {
                "left": image_to_base64(left, max_size=max_img),
                "front": image_to_base64(front, max_size=max_img),
                "right": image_to_base64(right, max_size=max_img),
            },
        }

        t0 = time.time()
        try:
            if not self._service_info:
                self.health()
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
        mo = data.get("model_output", {})
        arrive = _arrive_prob(mo.get("arrive_pred"))

        waypoints = mo.get("waypoints_ego") or data.get("waypoints") or []
        if self.use_all_model_waypoints and mo.get("all_model_waypoints_ego"):
            waypoints = mo.get("all_model_waypoints_ego")

        raw_recover_angle = mo.get("recover_angle")
        wp = _waypoints_forward_left_to_plan(
            waypoints,
            scale=self.waypoint_scale,
            max_norm=self.max_waypoint_norm_m,
            recover_angles=raw_recover_angle,
            use_recover_angle=self.use_recover_angle,
        )
        waypoint_plan = [_ego_forward_left_to_global(p.tolist()[:2], pose) for p in wp]

        recover_angle = None
        if raw_recover_angle is not None:
            flat = np.asarray(raw_recover_angle, dtype=np.float32).reshape(-1)
            if flat.size:
                recover_angle = float(flat[0])

        return PolicyResponse(
            waypoint_plan=waypoint_plan,
            stop=arrive > self.stop_threshold,
            arrive_pred=arrive,
            reason=f"OmniNav arrive={arrive:.3f}",
            latency_sec=latency,
            raw_output=data,
            metadata={
                "server_url": self.server_url,
                "service_info": self._service_info,
                "input_instruction": request.instruction,
                "input_phase": request.location_state.workflow_phase.value if request.location_state else "",
                "input_target_xy": request.target_xy,
                "input_pose": pose.to_dict(),
                "arrive_prob": arrive,
                "raw_arrive_pred": mo.get("arrive_pred"),
                "waypoint_source": mo.get("waypoint_source"),
                "recover_angle": recover_angle,
                "use_all_model_waypoints": self.use_all_model_waypoints,
                "use_recover_angle": self.use_recover_angle,
                "scaled_waypoint_plan": wp.tolist(),
                "raw_waypoints_ego": waypoints,
                "stop_threshold": self.stop_threshold,
            },
        )

    def close(self) -> None:
        pass
