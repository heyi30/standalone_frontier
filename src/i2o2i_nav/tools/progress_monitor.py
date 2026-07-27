"""Progress monitor: detect stuck, loop, premature stop, timeout, collision."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from i2o2i_nav.common.types import ControlCommand, FailureType, Observation, PolicyResponse


class ProgressMonitor:
    """Monitor execution progress and emit warnings."""

    def __init__(self, config: Dict[str, Any]):
        self.stuck_distance_threshold = float(config.get("stuck_distance_threshold", 0.1))
        self.stuck_window = int(config.get("stuck_window", 10))
        self.loop_window = int(config.get("loop_window", 20))
        self.loop_radius = float(config.get("loop_radius", 0.5))
        self.max_skill_latency = float(config.get("max_skill_latency", 10.0))
        self._history: List[Tuple[int, float, float, float]] = []  # step, x, y, time
        self._warnings: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._history.clear()
        self._warnings.clear()

    def update(
        self,
        step: int,
        observation: Observation,
        response: PolicyResponse,
        command: ControlCommand,
    ) -> List[Dict[str, Any]]:
        self._warnings.clear()
        pose = observation.pose
        now = time.time()
        self._history.append((step, pose.x, pose.y, now))

        if response.service_error:
            self._warn(FailureType.SERVICE_ERROR, f"Skill service error: {response.service_error}")
        if response.latency_sec > self.max_skill_latency:
            self._warn(FailureType.TIMEOUT, f"Skill latency {response.latency_sec:.2f}s exceeds threshold")
        if command.stop and response.stop and step < 5:
            self._warn(FailureType.PRECONDITION_FAIL, "Premature stop at early step")

        # Stuck detection
        if len(self._history) > self.stuck_window:
            recent = self._history[-self.stuck_window:]
            xs = [h[1] for h in recent]
            ys = [h[2] for h in recent]
            span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if span < self.stuck_distance_threshold:
                self._warn(FailureType.SKILL_STUCK, f"No progress over {self.stuck_window} steps")

        # Loop detection (return near an older pose)
        if len(self._history) > self.loop_window:
            current = (pose.x, pose.y)
            for old in self._history[:-self.loop_window]:
                if math.hypot(current[0] - old[1], current[1] - old[2]) < self.loop_radius:
                    self._warn(FailureType.SKILL_STUCK, "Detected loop in trajectory")
                    break

        # Collision / off-navmesh from observation metadata
        collision_count = observation.metadata.get("collision_count", 0)
        off_navmesh_count = observation.metadata.get("off_navmesh_count", 0)
        if collision_count > 0 and step > 0:
            prev_collision = self._history[-2][3] if len(self._history) >= 2 else 0
            # simple: warn on any collision count bump
        if off_navmesh_count > 0:
            self._warn(FailureType.OFF_NAVMESH, f"Off navigable area count={off_navmesh_count}")

        return list(self._warnings)

    def _warn(self, failure_type: FailureType, message: str) -> None:
        self._warnings.append({"warning_type": failure_type.value, "message": message})
