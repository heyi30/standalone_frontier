"""Mock skill adapter for P0 regression tests."""

from __future__ import annotations

import math
from typing import Any, Dict

from i2o2i_nav.common.types import ControlCommand, ControlMode, Pose, PolicyRequest, PolicyResponse
from i2o2i_nav.policy.base import BasePolicy


class MockPolicy(BasePolicy):
    """Deterministic mock skill that navigates toward a target or follows discrete actions."""

    name = "mock"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.mode = config.get("mode", "discrete")
        self.instruction = config.get("instruction", "mock navigation")
        self.target = None
        self.steps = 0

    def reset(self) -> None:
        self.steps = 0

    def act(self, request: PolicyRequest) -> PolicyResponse:
        self.steps += 1
        obs = request.observation
        if obs is None:
            return PolicyResponse(service_error="missing observation")

        target = request.target_xy
        if target is None and request.metadata.get("goal_name"):
            # placeholder: mock does not know sim goals, caller should provide target_xy
            target = (0.0, 0.0)
        elif target is None:
            target = (obs.pose.x + 1.0, obs.pose.y)

        dx = target[0] - obs.pose.x
        dy = target[1] - obs.pose.y
        dist = math.hypot(dx, dy)
        stop = dist < self.config.get("stop_distance", 0.3) or self.steps >= self.config.get("max_steps", 100)

        if self.mode == "waypoint":
            yaw = math.atan2(dy, dx) if dist > 1e-6 else obs.pose.yaw
            waypoint = Pose(obs.pose.x + dx * 0.5, obs.pose.y + dy * 0.5, yaw)
            return PolicyResponse(
                waypoint_plan=[waypoint],
                stop=stop,
                arrive_pred=1.0 if stop else 0.0,
                reason=f"mock waypoint to {target}",
            )

        # discrete mode
        if dist < self.config.get("stop_distance", 0.3):
            return PolicyResponse(
                action_commands=["stop"],
                action_magnitudes=self._mock_magnitudes(["stop"]),
                stop=True,
                arrive_pred=1.0,
                reason="reached target",
            )

        # choose action based on heading error
        target_yaw = math.atan2(dy, dx)
        yaw_err = (target_yaw - obs.pose.yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(yaw_err) < 0.3:
            action = "forward"
        elif yaw_err > 0:
            action = "left"
        else:
            action = "right"
        return PolicyResponse(
            action_commands=[action],
            action_magnitudes=self._mock_magnitudes([action]),
            stop=False,
            reason=f"heading_err={yaw_err:.2f}",
        )

    def _mock_magnitudes(self, actions: list[str]) -> list[float]:
        """Return explicit magnitudes only when configured; otherwise keep legacy behavior."""
        raw = self.config.get("mock_action_magnitude")
        if raw is None:
            return []
        return [float(raw) for _ in actions]
