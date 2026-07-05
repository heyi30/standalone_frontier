"""Provide current route segment / target_xy for outdoor navigation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from i2o2i_nav.common.types import Pose


def nearest_point_on_segment(
    p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
) -> Tuple[float, float]:
    """Project p onto segment ab, returning the closest point."""
    ax, ay = a
    bx, by = b
    px, py = p
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    if ab2 == 0:
        return a
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    return (ax + abx * t, ay + aby * t)


class RouteSegmentProvider:
    """Track progress along a global route and return the next subgoal."""

    def __init__(self, route: List[Tuple[float, float]], config: Dict[str, Any]):
        self.route = [tuple(float(c) for c in node) for node in route]
        self.reached_threshold = float(config.get("reached_threshold", 0.6))
        self.lookahead = int(config.get("lookahead_nodes", 1))
        self.current_index = 0

    def reset(self) -> None:
        self.current_index = 0

    def initialize_from_pose(self, pose: Pose) -> None:
        """Set current_index to the nearest route node."""
        if not self.route:
            return
        best_idx = 0
        best_dist = float("inf")
        for i, node in enumerate(self.route):
            d = math.hypot(pose.x - node[0], pose.y - node[1])
            if d < best_dist:
                best_dist = d
                best_idx = i
        self.current_index = best_idx

    def update_progress(self, pose: Pose) -> int:
        """Advance current_index if robot is close to the next node."""
        while self.current_index < len(self.route) - 1:
            node = self.route[self.current_index]
            dist = math.hypot(pose.x - node[0], pose.y - node[1])
            if dist <= self.reached_threshold:
                self.current_index += 1
            else:
                break
        return self.current_index

    def current_target(self) -> Optional[Tuple[float, float]]:
        if not self.route:
            return None
        idx = min(self.current_index + self.lookahead, len(self.route) - 1)
        return self.route[idx]

    def remaining_distance(self, pose: Pose) -> float:
        """Approximate remaining route distance."""
        if not self.route:
            return 0.0
        d = 0.0
        prev = (pose.x, pose.y)
        for i in range(self.current_index, len(self.route)):
            node = self.route[i]
            d += math.hypot(prev[0] - node[0], prev[1] - node[1])
            prev = node
        return d

    def progress_ratio(self, pose: Pose) -> float:
        """Return route progress between 0 and 1."""
        if len(self.route) < 2:
            return 1.0
        total = 0.0
        for i in range(len(self.route) - 1):
            total += math.hypot(
                self.route[i][0] - self.route[i + 1][0],
                self.route[i][1] - self.route[i + 1][1],
            )
        if total == 0:
            return 1.0
        remaining = self.remaining_distance(pose)
        return max(0.0, min(1.0, 1.0 - remaining / total))
