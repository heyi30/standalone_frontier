"""Trajectory evaluation utilities for VLN/LfD episodes.

Provides a single trajectory recording function and three evaluators:
- InstructEvaluator: NE, OS, SR, SPL
- ObjectGoalEvaluator: OS, SR
- PointGoalEvaluator: SS, DCR, TCR, SPL

Trajectory points are expected as (x, y, z) with optional timestamps.
Social zones are loaded from `chagee_social.json` and reference task trajectories
from `chagee_task_point_traj.json`.

Example usage:

    from pathlib import Path
    from i2o2i_nav.recording.evaluater import (
        TrajectoryPoint,
        EpisodeTrajectory,
        EvalConfig,
        InstructEvaluator,
        ObjectGoalEvaluator,
        PointGoalEvaluator,
        load_social_zones,
        load_reference_tasks,
        record_trajectory,
    )

    # Record an agent trajectory to disk.
    points = [
        TrajectoryPoint(0.0, 0.0, 0.0, 0.0),
        TrajectoryPoint(1.0, 0.0, 0.0, 1.0),
        TrajectoryPoint(2.0, 0.0, 0.0, 2.0),
    ]
    traj_path = Path("out/ep001/trajectory.json")
    record_trajectory(
        points,
        traj_path,
        episode_id="ep001",
        start_name="chagee_door",
        goal_name="chagee_counter",
        goal_pose=(5.042, -11.51, 0.0),
        instruction="go to the counter",
    )

    # Evaluate a point-goal episode with social awareness.
    zones = load_social_zones("dataset/chagee/chagee_social.json")
    refs = load_reference_tasks("dataset/chagee/chagee_task_point_traj.json")
    episode = EpisodeTrajectory(
        episode_id="ep001",
        start_name="chagee_door",
        goal_name="chagee_counter",
        goal_pose=(5.042, -11.51, 0.0),
        points=points,
    )

    config = EvalConfig(success_threshold_m=1.0, social_high_threshold=50.0)
    instruct_metrics = InstructEvaluator(config).evaluate(episode, refs)
    object_metrics = ObjectGoalEvaluator(config).evaluate(episode)
    point_metrics = PointGoalEvaluator(zones, config).evaluate(episode, refs)

    print(instruct_metrics.to_dict())
    print(object_metrics.to_dict())
    print(point_metrics.to_dict())
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryPoint:
    """A single agent pose sample."""

    x: float
    y: float
    z: float
    timestamp: float = 0.0


@dataclass(frozen=True)
class SocialZone:
    """A socially annotated polygonal region."""

    location: str
    social_score: float
    polygon: List[Tuple[float, float]]


@dataclass(frozen=True)
class ReferenceTask:
    """Precomputed reference data for a task keyed by (start_name, goal_name)."""

    start_name: str
    goal_name: str
    start_pose: Tuple[float, float, float]
    goal_pose: Tuple[float, float, float]
    ref_length: float
    trajectory: Tuple[TrajectoryPoint, ...] = ()


@dataclass(frozen=True)
class EpisodeTrajectory:
    """Agent trajectory plus task metadata required for evaluation."""

    episode_id: str
    start_name: str
    goal_name: str
    goal_pose: Tuple[float, float, float]
    points: Tuple[TrajectoryPoint, ...]
    instruction: Optional[str] = None


@dataclass(frozen=True)
class EvalConfig:
    """Hyperparameters for episode evaluation."""

    success_threshold_m: float = 3.0
    social_high_threshold: float = 50.0


@dataclass(frozen=True)
class InstructMetrics:
    """Metrics for instruction-following navigation."""

    ne: float
    oracle_success: bool
    success: bool
    spl: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObjectGoalMetrics:
    """Metrics for object-goal navigation."""

    oracle_success: bool
    success: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PointGoalMetrics:
    """Metrics for point-goal navigation with social awareness."""

    social_score: float
    dcr: float
    tcr: float
    spl: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_social_zones(path: Union[str, Path]) -> List[SocialZone]:
    """Load social zone polygons from ``chagee_social.json``.

    Args:
        path: Path to the social zones JSON file.

    Returns:
        A list of :class:`SocialZone` instances.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    zones: List[SocialZone] = []
    for item in raw:
        polygon = [(float(p[0]), float(p[1])) for p in item["point"]]
        zones.append(
            SocialZone(
                location=str(item.get("location", "")),
                social_score=float(item["social_score"]),
                polygon=polygon,
            )
        )
    return zones


def load_reference_tasks(path: Union[str, Path]) -> Dict[Tuple[str, str], ReferenceTask]:
    """Load reference task trajectories from ``chagee_task_point_traj.json``.

    Args:
        path: Path to the reference trajectories JSON file.

    Returns:
        Mapping ``(start_name, goal_name) -> ReferenceTask``. For every loaded
        entry the reverse key ``(goal_name, start_name)`` is also inserted with
        the trajectory reversed, so episodes run in the opposite direction can
        still be evaluated.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    refs: Dict[Tuple[str, str], ReferenceTask] = {}
    for item in raw:
        start_name = str(item["start_name"])
        goal_name = str(item["goal_name"])
        start_pose = (
            float(item["start_pose"][0]),
            float(item["start_pose"][1]),
            float(item["start_pose"][2]),
        )
        goal_pose = (
            float(item["goal_pose"][0]),
            float(item["goal_pose"][1]),
            float(item["goal_pose"][2]),
        )
        ref_points = tuple(
            TrajectoryPoint(
                x=float(p[0]),
                y=float(p[1]),
                z=float(p[2]),
                timestamp=0.0,
            )
            for p in item["trajectory"]
        )
        refs[(start_name, goal_name)] = ReferenceTask(
            start_name=start_name,
            goal_name=goal_name,
            start_pose=start_pose,
            goal_pose=goal_pose,
            ref_length=path_length(ref_points),
            trajectory=ref_points,
        )

    # Insert reversed entries so reverse-direction episodes can be evaluated.
    for (start_name, goal_name), ref in list(refs.items()):
        reverse_key = (goal_name, start_name)
        if reverse_key not in refs:
            reversed_points = tuple(reversed(ref.trajectory))
            refs[reverse_key] = ReferenceTask(
                start_name=goal_name,
                goal_name=start_name,
                start_pose=ref.goal_pose,
                goal_pose=ref.start_pose,
                ref_length=path_length(reversed_points),
                trajectory=reversed_points,
            )

    return refs


def load_recorded_trajectory(path: Union[str, Path]) -> EpisodeTrajectory:
    """Load a trajectory previously written by :func:`record_trajectory`."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    meta = raw["meta"]
    points = tuple(
        TrajectoryPoint(
            x=float(p["x"]),
            y=float(p["y"]),
            z=float(p["z"]),
            timestamp=float(p.get("timestamp", 0.0)),
        )
        for p in raw["points"]
    )
    return EpisodeTrajectory(
        episode_id=str(meta["episode_id"]),
        start_name=str(meta["start_name"]),
        goal_name=str(meta["goal_name"]),
        goal_pose=(
            float(meta["goal_pose"][0]),
            float(meta["goal_pose"][1]),
            float(meta["goal_pose"][2]),
        ),
        points=points,
        instruction=meta.get("instruction"),
    )


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def point_in_polygon(
    x: float, y: float, polygon: Sequence[Tuple[float, float]]
) -> bool:
    """Ray-casting test for a 2D point inside a polygon.

    Points on the boundary are considered inside.
    """
    inside = False
    n = len(polygon)
    if n == 0:
        return False

    x1, y1 = polygon[-1]
    for x2, y2 in polygon:
        # Check boundary first.
        if _point_on_segment(x, y, x1, y1, x2, y2):
            return True

        if ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
        ):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _point_on_segment(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> bool:
    """Return True if (px, py) lies on the segment (x1,y1)-(x2,y2)."""
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > 1e-9:
        return False
    dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
    return dot <= 1e-9


def social_score_at(
    x: float, y: float, zones: Sequence[SocialZone]
) -> float:
    """Return the maximum social score of all zones containing (x, y).

    Returns 0.0 if the point is outside every zone.
    """
    best = 0.0
    for zone in zones:
        if point_in_polygon(x, y, zone.polygon):
            if zone.social_score > best:
                best = zone.social_score
    return best


def _dist3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def path_length(points: Sequence[TrajectoryPoint]) -> float:
    """Sum of 3D Euclidean distances between consecutive points."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        total += _dist3d(
            (points[i - 1].x, points[i - 1].y, points[i - 1].z),
            (points[i].x, points[i].y, points[i].z),
        )
    return total


def min_distance_to_goal(
    points: Sequence[TrajectoryPoint], goal: Tuple[float, float, float]
) -> float:
    """Minimum 3D distance from any trajectory point to the goal."""
    if not points:
        return float("inf")
    return min(_dist3d((p.x, p.y, p.z), goal) for p in points)


# ---------------------------------------------------------------------------
# Recording function
# ---------------------------------------------------------------------------


def record_trajectory(
    points: Sequence[TrajectoryPoint],
    out_path: Union[str, Path],
    *,
    episode_id: str,
    start_name: str,
    goal_name: str,
    goal_pose: Sequence[float],
    instruction: Optional[str] = None,
) -> Path:
    """Persist an agent trajectory to disk for offline evaluation.

    Args:
        points: Sequence of sampled poses as ``(x, y, z)`` plus optional timestamps.
        out_path: Destination JSON file path.
        episode_id: Episode identifier.
        start_name: Name of the start location.
        goal_name: Name of the goal location.
        goal_pose: Target pose as ``(x, y, z)``.
        instruction: Optional natural-language instruction.

    Returns:
        The written file path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "episode_id": episode_id,
            "start_name": start_name,
            "goal_name": goal_name,
            "goal_pose": [float(goal_pose[0]), float(goal_pose[1]), float(goal_pose[2])],
            "instruction": instruction,
        },
        "points": [
            {
                "x": p.x,
                "y": p.y,
                "z": p.z,
                "timestamp": p.timestamp,
            }
            for p in points
        ],
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------


class InstructEvaluator:
    """Evaluate instruction-following episodes."""

    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = config or EvalConfig()

    def evaluate(
        self,
        episode: EpisodeTrajectory,
        refs: Dict[Tuple[str, str], ReferenceTask],
    ) -> InstructMetrics:
        """Compute NE, OS, SR, SPL for the episode."""
        if not episode.points:
            raise ValueError("Episode trajectory is empty")

        ne = _dist3d(
            (episode.points[-1].x, episode.points[-1].y, episode.points[-1].z),
            episode.goal_pose,
        )
        os = min_distance_to_goal(episode.points, episode.goal_pose) <= self.config.success_threshold_m
        sr = ne <= self.config.success_threshold_m

        ref = refs.get((episode.start_name, episode.goal_name))
        if ref is None:
            raise KeyError(
                f"No reference trajectory for ({episode.start_name}, {episode.goal_name})"
            )
        spl = _spl(sr, path_length(episode.points), ref.ref_length)

        return InstructMetrics(ne=float(ne), oracle_success=bool(os), success=bool(sr), spl=float(spl))


class ObjectGoalEvaluator:
    """Evaluate object-goal episodes."""

    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = config or EvalConfig()

    def evaluate(self, episode: EpisodeTrajectory) -> ObjectGoalMetrics:
        """Compute OS, SR for the episode."""
        if not episode.points:
            raise ValueError("Episode trajectory is empty")

        os = min_distance_to_goal(episode.points, episode.goal_pose) <= self.config.success_threshold_m
        ne = _dist3d(
            (episode.points[-1].x, episode.points[-1].y, episode.points[-1].z),
            episode.goal_pose,
        )
        sr = ne <= self.config.success_threshold_m
        return ObjectGoalMetrics(oracle_success=bool(os), success=bool(sr))


class PointGoalEvaluator:
    """Evaluate point-goal episodes with social-zone awareness."""

    def __init__(
        self,
        zones: Sequence[SocialZone],
        config: Optional[EvalConfig] = None,
    ):
        self.zones = tuple(zones)
        self.config = config or EvalConfig()

    def evaluate(
        self,
        episode: EpisodeTrajectory,
        refs: Dict[Tuple[str, str], ReferenceTask],
    ) -> PointGoalMetrics:
        """Compute SS, DCR, TCR, SPL for the episode."""
        if not episode.points:
            raise ValueError("Episode trajectory is empty")

        ss = self._social_score(episode)
        dcr = self._distance_coverage_ratio(episode)
        tcr = self._time_coverage_ratio(episode)

        ref = refs.get((episode.start_name, episode.goal_name))
        if ref is None:
            raise KeyError(
                f"No reference trajectory for ({episode.start_name}, {episode.goal_name})"
            )
        actual_length = path_length(episode.points)
        success = _dist3d(
            (episode.points[-1].x, episode.points[-1].y, episode.points[-1].z),
            episode.goal_pose,
        ) <= self.config.success_threshold_m
        spl = _spl(success, actual_length, ref.ref_length)

        return PointGoalMetrics(
            social_score=float(ss),
            dcr=float(dcr),
            tcr=float(tcr),
            spl=float(spl),
        )

    def _social_score(self, episode: EpisodeTrajectory) -> float:
        """Average social score across all trajectory points."""
        if not episode.points:
            return 0.0
        total = sum(
            social_score_at(p.x, p.y, self.zones) for p in episode.points
        )
        return total / len(episode.points)

    def _distance_coverage_ratio(self, episode: EpisodeTrajectory) -> float:
        """Ratio of trajectory length inside high-social-score zones."""
        if len(episode.points) < 2:
            return 0.0
        high_length = 0.0
        total_length = 0.0
        for i in range(1, len(episode.points)):
            a = episode.points[i - 1]
            b = episode.points[i]
            seg_len = _dist3d((a.x, a.y, a.z), (b.x, b.y, b.z))
            total_length += seg_len
            mid = ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
            if social_score_at(mid[0], mid[1], self.zones) >= self.config.social_high_threshold:
                high_length += seg_len
        if total_length == 0.0:
            return 0.0
        return high_length / total_length

    def _time_coverage_ratio(self, episode: EpisodeTrajectory) -> float:
        """Ratio of time spent inside high-social-score zones."""
        if len(episode.points) < 2:
            return 0.0
        high_time = 0.0
        total_time = 0.0
        for i in range(1, len(episode.points)):
            a = episode.points[i - 1]
            b = episode.points[i]
            dt = b.timestamp - a.timestamp
            if dt < 0:
                dt = 0.0
            total_time += dt
            mid = ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
            if social_score_at(mid[0], mid[1], self.zones) >= self.config.social_high_threshold:
                high_time += dt
        if total_time == 0.0:
            # No timestamps: fall back to segment-count ratio.
            high_segments = 0
            for i in range(1, len(episode.points)):
                a = episode.points[i - 1]
                b = episode.points[i]
                mid = ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
                if social_score_at(mid[0], mid[1], self.zones) >= self.config.social_high_threshold:
                    high_segments += 1
            return high_segments / (len(episode.points) - 1)
        return high_time / total_time


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _spl(success: bool, actual_length: float, shortest_length: float) -> float:
    """Success-weighted path length."""
    if shortest_length <= 0.0:
        return 0.0
    if actual_length <= 0.0:
        return 1.0 if success else 0.0
    return float(success) * shortest_length / max(actual_length, shortest_length)
