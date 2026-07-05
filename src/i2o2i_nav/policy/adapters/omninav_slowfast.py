"""OmniNav slow-fast HTTP skill adapter.

The server accepts four RGB views plus external frontiers in local
``[right, forward]`` meters and returns fast-branch waypoints in the same
local convention.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import requests

from i2o2i_nav.common.image_utils import image_to_base64
from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import Pose, PolicyRequest, PolicyResponse
from i2o2i_nav.policy.base import BasePolicy


def _pair(value: Any, field_name: str) -> Tuple[float, float]:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"{field_name} must contain two numbers")
    return float(arr[0]), float(arr[1])


def right_forward_to_global(local_xz: Sequence[float], pose: Pose) -> Pose:
    """Convert local ``[right, forward]`` meters into a world-frame pose."""
    right, forward = _pair(local_xz, "local_xz")
    cos_yaw = math.cos(pose.yaw)
    sin_yaw = math.sin(pose.yaw)
    dx = cos_yaw * forward + sin_yaw * right
    dy = sin_yaw * forward - cos_yaw * right
    yaw = pose.yaw if abs(dx) < 1e-9 and abs(dy) < 1e-9 else math.atan2(dy, dx)
    return Pose(x=pose.x + dx, y=pose.y + dy, yaw=yaw)


class OmniNavSlowFastPolicy(BasePolicy):
    """Adapter for ``/health``, ``/reset`` and ``/predict``."""

    name = "omninav_slowfast"

    def __init__(self, config: Mapping[str, Any]):
        super().__init__(dict(config))
        self.config = dict(config)
        self.logger = get_logger("skill.omninav_slowfast")

        map_config = config.get("map", {}) if isinstance(config.get("map"), Mapping) else {}
        self.server_url = str(config.get("server_url", "http://127.0.0.1:8020")).rstrip("/")
        self.timeout = float(config.get("timeout_sec", 30.0))
        self.health_timeout = float(config.get("health_timeout_sec", min(self.timeout, 5.0)))
        self.reset_on_episode = bool(config.get("reset_on_episode", True))
        self.health_on_reset = bool(config.get("health_on_reset", True))

        self.image_width = int(config.get("image_width", 640))
        self.image_height = int(config.get("image_height", 480))
        self.image_format = str(config.get("image_format", "JPEG"))
        self.image_quality = int(config.get("image_quality", 85))

        self.instruction = str(config.get("instruction", config.get("prompt", "")))
        self.object_category = str(config.get("object_category", ""))
        self.meters_per_pixel = float(config.get("meters_per_pixel", map_config.get("meters_per_pixel", 0.1)))
        self.map_width = int(config.get("width", map_config.get("width", 1024)))
        self.map_height = int(config.get("height", map_config.get("height", 1024)))
        self.origin_x = float(config.get("origin_x", map_config.get("origin_x", 0.0)))
        self.origin_y = float(config.get("origin_y", map_config.get("origin_y", 0.0)))
        self.stop_on_final_decision = bool(config.get("stop_on_final_decision", True))
        self.stop_threshold = float(config.get("stop_threshold", 0.5))
        self._service_info: Dict[str, Any] = {}

    def health(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.server_url}/health", timeout=self.health_timeout)
            resp.raise_for_status()
            self._service_info = resp.json()
            return self._service_info
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def reset(self) -> None:
        if not self.reset_on_episode:
            return
        if self.health_on_reset and not self._service_info:
            self.health()
        try:
            resp = requests.post(f"{self.server_url}/reset", json={}, timeout=self.timeout)
            resp.raise_for_status()
        except Exception as exc:
            self.logger.warning(f"OmniNav slow-fast /reset failed: {exc}")

    def act(self, request: PolicyRequest) -> PolicyResponse:
        if request.observation is None:
            return PolicyResponse(service_error="missing observation")

        obs = request.observation
        rgb_views = obs.metadata.get("rgb_views", {})
        front = rgb_views.get("front", obs.rgb_front)
        map_metadata = self._metadata_block(request, "frontier")
        frontiers = request.metadata.get("frontiers", map_metadata.get("frontiers", []))

        return self.predict_pose(
            frontiers=frontiers,
            current_pose=obs.pose,
            rgb_front=front,
            rgb_left=rgb_views.get("left", front),
            rgb_back=rgb_views.get("back", front),
            rgb_right=rgb_views.get("right", front),
            instruction=request.instruction or self.instruction,
            object_category=self.object_category,
            map_metadata=map_metadata,
        )

    def predict_pose(
        self,
        *,
        frontiers: Sequence[Any],
        current_pose: Pose,
        rgb_front: np.ndarray,
        rgb_left: np.ndarray,
        rgb_back: np.ndarray,
        rgb_right: np.ndarray,
        instruction: Optional[str] = None,
        object_category: Optional[str] = None,
        map_metadata: Optional[Mapping[str, Any]] = None,
    ) -> PolicyResponse:
        map_metadata = dict(map_metadata or {})
        t0 = time.time()
        payload = self._build_payload(
            frontiers=frontiers,
            current_pose=current_pose,
            rgb_views={
                "front": rgb_front,
                "left": rgb_left,
                "back": rgb_back,
                "right": rgb_right,
            },
            instruction=instruction or self.instruction,
            object_category=object_category or self.object_category,
            map_metadata=map_metadata,
        )

        if not self._service_info:
            self.health()
        resp = requests.post(f"{self.server_url}/predict", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        waypoint_local = self._last_fast_waypoint(data)
        waypoint_plan = [right_forward_to_global(waypoint_local, current_pose)]
        slow = data["slow"]
        fast = data["fast"]
        final_decision = bool(data.get("is_final_decision", False) or slow.get("is_final_decision", False))
        arrive_pred = float(np.asarray(fast["arrive_pred"], dtype=np.float32).reshape(-1)[-1])

        return PolicyResponse(
            waypoint_plan=waypoint_plan,
            stop=(final_decision and self.stop_on_final_decision) or arrive_pred > self.stop_threshold,
            arrive_pred=arrive_pred,
            reason=f"slow_final={final_decision}, waypoint={waypoint_local}",
            latency_sec=time.time() - t0,
            raw_output=data,
            metadata={
                "server_url": self.server_url,
                "input_agent_pixel": payload["agent_pixel"],
                "input_agent_yaw": payload["agent_yaw"],
                "input_frontiers": payload["frontiers"],
                "raw_waypoint_local_right_forward": waypoint_local,
                "selected_frontier_index": slow.get("selected_frontier_index"),
                "target_local_xz": slow.get("target_local_xz"),
            },
        )

    def _build_payload(
        self,
        *,
        frontiers: Sequence[Any],
        current_pose: Pose,
        rgb_views: Mapping[str, np.ndarray],
        instruction: str,
        object_category: str,
        map_metadata: Mapping[str, Any],
    ) -> Dict[str, Any]:
        max_img = max(self.image_width, self.image_height)
        payload: Dict[str, Any] = {
            "instruction": instruction,
            "meters_per_pixel": float(map_metadata.get("meters_per_pixel", self.meters_per_pixel)),
            "agent_pixel": list(self._agent_pixel(current_pose, map_metadata)),
            "agent_yaw": self._agent_yaw(map_metadata),
            "frontiers": self._frontiers_payload(frontiers),
            "images": {
                name: image_to_base64(
                    rgb_views[name],
                    format=self.image_format,
                    quality=self.image_quality,
                    max_size=max_img,
                )
                for name in ("front", "left", "back", "right")
            },
        }
        if object_category:
            payload["object_category"] = object_category
        return payload

    def _frontiers_payload(self, frontiers: Sequence[Any]) -> list[Dict[str, Any]]:
        items = [] if frontiers is None else frontiers
        payload = []
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise ValueError(f"frontiers[{index}] must be a dict with local_xz")
            frontier_id = str(item.get("id", f"f{index}"))
            local_xz = item.get("local_xz")
            right, forward = _pair(local_xz, f"frontiers[{index}].local_xz")
            payload.append({"id": frontier_id, "local_xz": [right, forward]})
        return payload

    def _last_fast_waypoint(self, data: Mapping[str, Any]) -> list[float]:
        waypoints = data["fast"]["waypoints_ego_meters"]
        arr = np.asarray(waypoints, dtype=np.float64)
        point = arr.reshape(-1, arr.shape[-1])[-1, :2] if arr.ndim > 1 else arr.reshape(-1)[:2]
        return [float(point[0]), float(point[1])]

    def _agent_pixel(self, pose: Pose, map_metadata: Mapping[str, Any]) -> Tuple[float, float]:
        if "agent_pixel" in map_metadata:
            return _pair(map_metadata["agent_pixel"], "agent_pixel")
        meters_per_pixel = float(map_metadata.get("meters_per_pixel", self.meters_per_pixel))
        width = int(map_metadata.get("width", self.map_width))
        height = int(map_metadata.get("height", self.map_height))
        origin_x = float(map_metadata.get("origin_x", self.origin_x))
        origin_y = float(map_metadata.get("origin_y", self.origin_y))
        col = math.floor(((pose.x - origin_x) / meters_per_pixel) + width * 0.5)
        row = math.floor(((origin_y - pose.y) / meters_per_pixel) + height * 0.5)
        return float(row), float(col)

    def _agent_yaw(self, map_metadata: Mapping[str, Any]) -> float:
        return float(map_metadata["agent_yaw"])

    def _metadata_block(self, request: PolicyRequest, key: str) -> Dict[str, Any]:
        block: Dict[str, Any] = {}
        if request.observation is not None:
            value = request.observation.metadata.get(key)
            if isinstance(value, Mapping):
                block.update(value)
        value = request.metadata.get(key)
        if isinstance(value, Mapping):
            block.update(value)
        return block
