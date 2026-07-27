"""SocialNav HTTP skill adapter."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from i2o2i_nav.common.image_utils import image_to_base64
from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import Pose, PolicyRequest, PolicyResponse
from i2o2i_nav.policy.base import BasePolicy


def _load_route_points(amap_route_path: Optional[str]) -> List[Tuple[float, float]]:
    """Load world-frame route points from an AMap-like route JSON.

    Returns an empty list if the path is missing or unreadable.
    """
    if not amap_route_path:
        return []
    path = Path(amap_route_path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        route = data.get("route", {})
        paths = route.get("paths", [])
        points: List[Tuple[float, float]] = []
        for path_item in paths:
            for step in path_item.get("steps", []):
                for pt in step.get("polyline_world", []):
                    if len(pt) >= 2:
                        points.append((float(pt[0]), float(pt[1])))
        # Deduplicate while preserving order.
        seen: set = set()
        deduped: List[Tuple[float, float]] = []
        for p in points:
            key = (round(p[0], 4), round(p[1], 4))
            if key not in seen:
                seen.add(key)
                deduped.append(p)
        return deduped
    except Exception:
        return []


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


def ego_left_forward_to_global(ego_point: List[float], current_pose: Pose) -> Pose:
    """Convert [left, forward] ego waypoint to world Pose.

    SocialNav server returns waypoints in [left, forward] format
    (col 0 = left, col 1 = forward). Convert to world coordinates.
    """
    left = float(ego_point[0])
    forward = float(ego_point[1])
    yaw = current_pose.yaw
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    dx = cos_yaw * forward - sin_yaw * left
    dy = sin_yaw * forward + cos_yaw * left
    target_yaw = math.atan2(dy, dx)
    return Pose(x=current_pose.x + dx, y=current_pose.y + dy, yaw=target_yaw)


class SocialNavPolicy(BasePolicy):
    """Adapter for SocialNav HTTP server."""

    name = "socialnav"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.server_url = config.get("server_url", "http://127.0.0.1:8000").rstrip("/")
        self.timeout = float(config.get("timeout_sec", 30.0))
        self.step_scale = float(config.get("step_scale", 0.3))
        self.reset_on_episode = bool(config.get("reset_on_episode", True))
        self.image_width = int(config.get("image_width", 640))
        self.image_height = int(config.get("image_height", 480))
        self.waypoint_scale = float(config.get("waypoint_scale", 1.0))
        self.max_waypoint_norm_m = config.get("max_waypoint_norm_m")
        self.stop_threshold = float(config.get("stop_threshold", 0.5))
        raw_goal_stop_distance = config.get("final_goal_stop_distance_m", config.get("goal_stop_distance_m"))
        self.final_goal_stop_distance_m = (
            float(raw_goal_stop_distance) if raw_goal_stop_distance is not None else None
        )
        self.subgoal_lookahead_m = float(config.get("subgoal_lookahead_m", 5.0))
        self.subgoal_reached_m = float(config.get("subgoal_reached_m", 2.0))
        self.logger = get_logger("skill.socialnav")

        self._route_points = _load_route_points(config.get("amap_route_path"))
        self._subgoal_index = 0
        self._final_target_xy: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._subgoal_index = 0
        self._final_target_xy = None
        if self.reset_on_episode:
            try:
                resp = requests.post(f"{self.server_url}/reset", timeout=self.timeout)
                resp.raise_for_status()
            except Exception as exc:
                self.logger.warning(f"SocialNav /reset failed: {exc}")

    def _select_subgoal(self, pose: Pose, final_target_xy: Tuple[float, float]) -> Tuple[float, float]:
        """Choose a nearby route subgoal as the immediate target for SocialNav.

        SocialNav is trained for short-range target following. Sending the final
        goal 100+ meters away produces poor waypoints. When a route file is
        available, we advance along the route subgoals instead.
        """
        if not self._route_points:
            return final_target_xy

        # Cache the final goal so we can keep using it after the last subgoal.
        if self._final_target_xy is None:
            self._final_target_xy = final_target_xy

        # Advance subgoal index while the current subgoal is close enough.
        while (
            self._subgoal_index < len(self._route_points)
            and math.dist((pose.x, pose.y), self._route_points[self._subgoal_index])
            < self.subgoal_reached_m
        ):
            self._subgoal_index += 1

        if self._subgoal_index >= len(self._route_points):
            return self._final_target_xy

        # Look ahead to a subgoal at least subgoal_lookahead_m away, so the
        # model sees a meaningful forward target.
        chosen = self._route_points[self._subgoal_index]
        for idx in range(self._subgoal_index, len(self._route_points)):
            pt = self._route_points[idx]
            if math.dist((pose.x, pose.y), pt) >= self.subgoal_lookahead_m:
                chosen = pt
                self._subgoal_index = idx
                break

        return chosen

    def act(self, request: PolicyRequest) -> PolicyResponse:
        if request.observation is None:
            return PolicyResponse(service_error="missing observation")
        if request.target_xy is None:
            return PolicyResponse(service_error="missing target_xy")

        pose = request.observation.pose
        target_xy = self._select_subgoal(pose, tuple(request.target_xy))
        payload = {
            "schema": "socialnav.vla_input.lwy_aligned",
            "image": image_to_base64(
                request.observation.rgb_front,
                max_size=max(self.image_width, self.image_height),
            ),
            "instruction": request.instruction or "Follow the outdoor route to the destination.",
            "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw},
            "target": {"x": target_xy[0], "y": target_xy[1]},
            "step_scale": self.step_scale,
        }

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
        waypoints_ego = model_output.get("waypoints_ego", [])
        # Handle [1, 5, 2] batch shape
        if (
            len(waypoints_ego) == 1
            and isinstance(waypoints_ego[0], list)
            and waypoints_ego[0]
            and isinstance(waypoints_ego[0][0], list)
        ):
            waypoints_ego = waypoints_ego[0]

        # Convert [left, forward] -> [forward, left] and apply scale / clipping.
        scaled = []
        for p in waypoints_ego:
            left = float(p[0]) * self.waypoint_scale
            forward = float(p[1]) * self.waypoint_scale
            if self.max_waypoint_norm_m is not None:
                norm = math.hypot(forward, left)
                limit = float(self.max_waypoint_norm_m)
                if limit > 0 and norm > limit:
                    scale = limit / norm
                    forward *= scale
                    left *= scale
            scaled.append([left, forward])

        waypoint_plan = [ego_left_forward_to_global(p, pose) for p in scaled]
        arrive_pred = _arrive_prob(model_output.get("arrive_pred"))
        final_target_xy = tuple(request.target_xy)
        final_goal_distance_m = math.dist((pose.x, pose.y), final_target_xy)
        final_goal_distance_stop = (
            self.final_goal_stop_distance_m is not None
            and final_goal_distance_m <= self.final_goal_stop_distance_m
        )
        arrive_stop = arrive_pred > self.stop_threshold

        return PolicyResponse(
            waypoint_plan=waypoint_plan,
            stop=arrive_stop or final_goal_distance_stop,
            arrive_pred=arrive_pred,
            reason=(
                f"waypoints={len(waypoint_plan)}, arrive_stop={arrive_stop}, "
                f"final_goal_distance_stop={final_goal_distance_stop}"
            ),
            latency_sec=latency,
            raw_output=data,
            metadata={
                "history_size": data.get("history_size"),
                "step_scale": self.step_scale,
                "server_url": self.server_url,
                "target_xy": request.target_xy,
                "input_instruction": request.instruction,
                "input_phase": request.location_state.workflow_phase.value if request.location_state else "",
                "input_pose": pose.to_dict(),
                "raw_waypoints_ego": waypoints_ego,
                "scaled_waypoints_ego": scaled,
                "waypoint_scale": self.waypoint_scale,
                "max_waypoint_norm_m": self.max_waypoint_norm_m,
                "stop_threshold": self.stop_threshold,
                "final_goal_stop_distance_m": self.final_goal_stop_distance_m,
                "final_goal_distance_m": final_goal_distance_m,
                "final_goal_distance_stop": final_goal_distance_stop,
            },
        )

    def health(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.server_url}/health", timeout=5.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def close(self) -> None:
        pass
