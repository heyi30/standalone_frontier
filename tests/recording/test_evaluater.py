"""Unit tests for the evaluater module."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from i2o2i_nav.recording.evaluater import (
    EpisodeTrajectory,
    EvalConfig,
    InstructEvaluator,
    ObjectGoalEvaluator,
    PointGoalEvaluator,
    ReferenceTask,
    SocialZone,
    TrajectoryPoint,
    load_recorded_trajectory,
    load_reference_tasks,
    load_social_zones,
    point_in_polygon,
    record_trajectory,
    social_score_at,
)


@pytest.fixture
def square_zone() -> SocialZone:
    return SocialZone(
        location="outdoor",
        social_score=80.0,
        polygon=[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
    )


@pytest.fixture
def low_zone() -> SocialZone:
    return SocialZone(
        location="outdoor",
        social_score=30.0,
        polygon=[(3.0, 0.0), (5.0, 0.0), (5.0, 2.0), (3.0, 2.0)],
    )


@pytest.fixture
def high_zone() -> SocialZone:
    return SocialZone(
        location="outdoor",
        social_score=80.0,
        polygon=[(6.0, 0.0), (8.0, 0.0), (8.0, 2.0), (6.0, 2.0)],
    )


@pytest.fixture
def config() -> EvalConfig:
    return EvalConfig(success_threshold_m=3.0, social_high_threshold=50.0)


def test_point_in_polygon(square_zone: SocialZone) -> None:
    poly = square_zone.polygon
    # Inside.
    assert point_in_polygon(1.0, 1.0, poly) is True
    # Outside.
    assert point_in_polygon(3.0, 1.0, poly) is False
    # Vertex.
    assert point_in_polygon(0.0, 0.0, poly) is True
    # Edge.
    assert point_in_polygon(1.0, 0.0, poly) is True


def test_social_score_at_overlapping_zones(square_zone: SocialZone, low_zone: SocialZone) -> None:
    # Overlapping not possible with the given fixtures, but we can place a small zone inside.
    inner = SocialZone(
        location="outdoor",
        social_score=60.0,
        polygon=[(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)],
    )
    zones = [square_zone, inner]
    # Point inside both should pick the higher score.
    assert social_score_at(1.0, 1.0, zones) == 80.0
    # Point outside all zones.
    assert social_score_at(10.0, 10.0, zones) == 0.0


def test_load_social_zones(tmp_path: Path) -> None:
    path = tmp_path / "social.json"
    payload = [
        {
            "location": "outdoor",
            "social_score": 80.0,
            "edge": [],
            "point": [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
        }
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    zones = load_social_zones(path)
    assert len(zones) == 1
    assert zones[0].social_score == 80.0
    assert zones[0].polygon == [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]


def test_record_and_load_roundtrip(tmp_path: Path) -> None:
    points = [
        TrajectoryPoint(0.0, 0.0, 0.0, 0.0),
        TrajectoryPoint(1.0, 0.0, 0.0, 1.0),
        TrajectoryPoint(2.0, 0.0, 0.0, 2.0),
    ]
    out = tmp_path / "traj.json"
    record_trajectory(
        points,
        out,
        episode_id="ep001",
        start_name="door",
        goal_name="counter",
        goal_pose=(2.0, 0.0, 0.0),
        instruction="go to counter",
    )
    loaded = load_recorded_trajectory(out)
    assert loaded.episode_id == "ep001"
    assert loaded.start_name == "door"
    assert loaded.goal_name == "counter"
    assert loaded.goal_pose == (2.0, 0.0, 0.0)
    assert loaded.instruction == "go to counter"
    assert len(loaded.points) == 3
    assert loaded.points[-1].x == 2.0


def make_straight_episode(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    n: int,
    *,
    overshoot: bool = False,
) -> EpisodeTrajectory:
    """Create a straight-line 3D trajectory from start to goal."""
    points: list[TrajectoryPoint] = []
    for i in range(n):
        t = i / (n - 1)
        x = start[0] + t * (goal[0] - start[0])
        y = start[1] + t * (goal[1] - start[1])
        z = start[2] + t * (goal[2] - start[2])
        if overshoot and i == n - 1:
            x += 2.0
        points.append(TrajectoryPoint(x, y, z, timestamp=float(i)))
    return EpisodeTrajectory(
        episode_id="ep",
        start_name="door",
        goal_name="counter",
        goal_pose=goal,
        points=tuple(points),
    )


def test_instruct_metrics_success(config: EvalConfig) -> None:
    start = (0.0, 0.0, 0.0)
    goal = (5.0, 0.0, 0.0)
    ep = make_straight_episode(start, goal, 6)  # 1m spacing, ends exactly at goal
    refs = {
        ("door", "counter"): ReferenceTask(
            start_name="door",
            goal_name="counter",
            start_pose=(0.0, 0.0, 0.0),
            goal_pose=goal,
            ref_length=5.0,
        )
    }
    metrics = InstructEvaluator(config).evaluate(ep, refs)
    assert metrics.ne == pytest.approx(0.0, abs=1e-9)
    assert metrics.oracle_success is True
    assert metrics.success is True
    assert metrics.spl == pytest.approx(1.0, abs=1e-9)


def test_instruct_metrics_failure(config: EvalConfig) -> None:
    start = (0.0, 0.0, 0.0)
    goal = (5.0, 0.0, 0.0)
    ep = make_straight_episode(start, goal, 6, overshoot=True)  # ends 2m past goal
    refs = {
        ("door", "counter"): ReferenceTask(
            start_name="door",
            goal_name="counter",
            start_pose=(0.0, 0.0, 0.0),
            goal_pose=goal,
            ref_length=5.0,
        )
    }
    metrics = InstructEvaluator(config).evaluate(ep, refs)
    assert metrics.ne == pytest.approx(2.0, abs=1e-9)
    assert metrics.oracle_success is True
    assert metrics.success is False
    assert metrics.spl == 0.0


def test_instruct_metrics_oracle_only_success(config: EvalConfig) -> None:
    """Agent passes near the goal but stops outside the threshold."""
    start = (0.0, 0.0, 0.0)
    goal = (5.0, 0.0, 0.0)
    # 11 points, 0.5m spacing: point at index 10 is at 5.0m (goal),
    # but the last point is offset.
    points = []
    for i in range(11):
        x = i * 0.5
        points.append(TrajectoryPoint(x, 0.0, 0.0, timestamp=float(i)))
    points[-1] = TrajectoryPoint(5.0, 1.5, 0.0, timestamp=10.0)  # 1.5m from goal

    ep = EpisodeTrajectory(
        episode_id="ep",
        start_name="door",
        goal_name="counter",
        goal_pose=goal,
        points=tuple(points),
        instruction="go",
    )
    refs = {
        ("door", "counter"): ReferenceTask(
            start_name="door",
            goal_name="counter",
            start_pose=(0.0, 0.0, 0.0),
            goal_pose=goal,
            ref_length=5.0,
        )
    }
    metrics = InstructEvaluator(config).evaluate(ep, refs)
    assert metrics.oracle_success is True
    assert metrics.success is False


def test_instruct_missing_reference_raises(config: EvalConfig) -> None:
    ep = make_straight_episode((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2)
    with pytest.raises(KeyError):
        InstructEvaluator(config).evaluate(ep, refs={})


def test_object_goal_metrics(config: EvalConfig) -> None:
    start = (0.0, 0.0, 0.0)
    goal = (2.0, 0.0, 0.0)
    ep = make_straight_episode(start, goal, 5)  # ends at goal
    metrics = ObjectGoalEvaluator(config).evaluate(ep)
    assert metrics.oracle_success is True
    assert metrics.success is True


def test_object_goal_metrics_failure(config: EvalConfig) -> None:
    start = (0.0, 0.0, 0.0)
    goal = (2.0, 0.0, 0.0)
    ep = make_straight_episode(start, goal, 5, overshoot=True)  # ends 2m past goal
    metrics = ObjectGoalEvaluator(config).evaluate(ep)
    assert metrics.oracle_success is True
    assert metrics.success is False


def test_point_goal_metrics(config: EvalConfig, square_zone: SocialZone) -> None:
    """Trajectory goes from outside -> inside high zone -> outside."""
    points = [
        TrajectoryPoint(-1.0, 1.0, 0.0, 0.0),
        TrajectoryPoint(0.0, 1.0, 0.0, 1.0),
        TrajectoryPoint(1.0, 1.0, 0.0, 2.0),
        TrajectoryPoint(2.0, 1.0, 0.0, 3.0),
        TrajectoryPoint(3.0, 1.0, 0.0, 4.0),
    ]
    ep = EpisodeTrajectory(
        episode_id="ep",
        start_name="door",
        goal_name="counter",
        goal_pose=(3.0, 1.0, 0.0),
        points=tuple(points),
    )
    refs = {
        ("door", "counter"): ReferenceTask(
            start_name="door",
            goal_name="counter",
            start_pose=(0.0, 0.0, 0.0),
            goal_pose=(3.0, 1.0, 0.0),
            ref_length=4.0,
        )
    }
    metrics = PointGoalEvaluator([square_zone], config).evaluate(ep, refs)
    # SS: scores per point are 0, 80, 80, 80, 0 -> mean 48
    assert metrics.social_score == pytest.approx(48.0, abs=1e-9)
    # DCR: segments inside high zone: (0,0)-(1,1) midpoint inside? (0.5,1) inside yes;
    # (1,1)-(2,1) midpoint (1.5,1) inside yes; (2,1)-(3,1) midpoint (2.5,1) outside.
    # So 2 of 4 unit segments inside -> 0.5.
    assert metrics.dcr == pytest.approx(0.5, abs=1e-9)
    # TCR: same segment pattern with equal timestamps -> 0.5.
    assert metrics.tcr == pytest.approx(0.5, abs=1e-9)
    # SPL: successful, actual length = 4.0, ref length = 4.0 -> 1.0.
    assert metrics.spl == pytest.approx(1.0, abs=1e-9)


def test_point_goal_metrics_no_timestamps(
    config: EvalConfig, square_zone: SocialZone
) -> None:
    """When timestamps are all zero, TCR falls back to segment-count ratio."""
    points = [
        TrajectoryPoint(-1.0, 1.0, 0.0, 0.0),
        TrajectoryPoint(0.0, 1.0, 0.0, 0.0),
        TrajectoryPoint(1.0, 1.0, 0.0, 0.0),
        TrajectoryPoint(2.0, 1.0, 0.0, 0.0),
        TrajectoryPoint(3.0, 1.0, 0.0, 0.0),
    ]
    ep = EpisodeTrajectory(
        episode_id="ep",
        start_name="door",
        goal_name="counter",
        goal_pose=(3.0, 1.0, 0.0),
        points=tuple(points),
    )
    refs = {
        ("door", "counter"): ReferenceTask(
            start_name="door",
            goal_name="counter",
            start_pose=(0.0, 0.0, 0.0),
            goal_pose=(3.0, 1.0, 0.0),
            ref_length=4.0,
        )
    }
    metrics = PointGoalEvaluator([square_zone], config).evaluate(ep, refs)
    assert metrics.tcr == pytest.approx(0.5, abs=1e-9)


def test_point_goal_missing_reference_raises(
    config: EvalConfig, square_zone: SocialZone
) -> None:
    ep = make_straight_episode((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2)
    with pytest.raises(KeyError):
        PointGoalEvaluator([square_zone], config).evaluate(ep, refs={})


def test_empty_trajectory_raises(config: EvalConfig) -> None:
    ep = EpisodeTrajectory(
        episode_id="ep",
        start_name="door",
        goal_name="counter",
        goal_pose=(1.0, 0.0, 0.0),
        points=(),
    )
    with pytest.raises(ValueError):
        InstructEvaluator(config).evaluate(ep, refs={})
    with pytest.raises(ValueError):
        ObjectGoalEvaluator(config).evaluate(ep)
    with pytest.raises(ValueError):
        PointGoalEvaluator([], config).evaluate(ep, refs={})


def test_spl_with_longer_path(config: EvalConfig) -> None:
    """SPL penalizes paths longer than the reference."""
    start = (0.0, 0.0, 0.0)
    goal = (4.0, 0.0, 0.0)
    # Reference length is 4.0; agent walks 8.0 then reaches goal.
    points = [TrajectoryPoint(float(i), 0.0, 0.0, float(i)) for i in range(9)]
    points[-1] = TrajectoryPoint(4.0, 0.0, 0.0, 8.0)  # reach goal but path length 8
    ep = EpisodeTrajectory(
        episode_id="ep",
        start_name="door",
        goal_name="counter",
        goal_pose=goal,
        points=tuple(points),
    )
    refs = {
        ("door", "counter"): ReferenceTask(
            start_name="door",
            goal_name="counter",
            start_pose=(0.0, 0.0, 0.0),
            goal_pose=goal,
            ref_length=4.0,
        )
    }
    metrics = InstructEvaluator(config).evaluate(ep, refs)
    assert metrics.spl == pytest.approx(0.4, abs=1e-9)


def test_usage_example(tmp_path: Path) -> None:
    """End-to-end usage example: record trajectory, load data, evaluate.

    This test doubles as a runnable example for the evaluater module.
    Replace the synthetic social/reference paths below with
    ``dataset/chagee/chagee_social.json`` and
    ``dataset/chagee/chagee_task_point_traj.json`` for real episodes.
    """
    # --- 1. Prepare synthetic social zones (normally chagee_social.json) ---
    social_path = tmp_path / "social.json"
    social_path.write_text(
        json.dumps(
            [
                {
                    "location": "outdoor",
                    "social_score": 80.0,
                    "edge": [],
                    "point": [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
                }
            ]
        ),
        encoding="utf-8",
    )

    # --- 2. Prepare synthetic reference trajectory (normally chagee_task_point_traj.json) ---
    ref_path = tmp_path / "refs.json"
    ref_path.write_text(
        json.dumps(
            [
                {
                    "start_name": "door",
                    "start_pose": [0.0, 0.0, 0.0],
                    "goal_name": "counter",
                    "goal_pose": [4.0, 0.0, 0.0],
                    "trajectory": [[i, 0.0, 0.0] for i in range(5)],
                }
            ]
        ),
        encoding="utf-8",
    )

    # --- 3. Record agent trajectory ---
    points = [TrajectoryPoint(float(i), 0.0, 0.0, float(i)) for i in range(5)]
    traj_path = tmp_path / "trajectory.json"
    record_trajectory(
        points,
        traj_path,
        episode_id="ep001",
        start_name="door",
        goal_name="counter",
        goal_pose=(4.0, 0.0, 0.0),
        instruction="go to the counter",
    )

    # --- 4. Load resources ---
    zones = load_social_zones(social_path)
    refs = load_reference_tasks(ref_path)
    episode = load_recorded_trajectory(traj_path)

    # --- 5. Evaluate ---
    config = EvalConfig(success_threshold_m=3.0, social_high_threshold=50.0)
    instruct = InstructEvaluator(config).evaluate(episode, refs)
    object_goal = ObjectGoalEvaluator(config).evaluate(episode)
    point_goal = PointGoalEvaluator(zones, config).evaluate(episode, refs)

    # --- 6. Use results ---
    print("Instruct:", instruct.to_dict())
    print("ObjectGoal:", object_goal.to_dict())
    print("PointGoal:", point_goal.to_dict())

    assert instruct.success is True
    assert object_goal.success is True
    assert point_goal.spl == pytest.approx(1.0, abs=1e-9)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate a recorded trajectory JSON file."
    )
    parser.add_argument(
        "trajectory",
        type=Path,
        help="Path to the trajectory JSON file produced by record_trajectory().",
    )
    parser.add_argument(
        "--task-type",
        type=str,
        choices=["instruct", "object_goal", "point_goal"],
        default=None,
        help="Task type to evaluate. Overrides the 'task_type' field in the trajectory JSON.",
    )
    parser.add_argument(
        "--social-zones",
        type=Path,
        default=None,
        help="Path to social zones JSON (default: <project_root>/dataset/chagee/chagee_social.json).",
    )
    parser.add_argument(
        "--reference-tasks",
        type=Path,
        default=None,
        help="Path to reference tasks JSON (default: <project_root>/dataset/chagee/chagee_task_point_traj.json).",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=3.0,
        help="Success threshold in meters (default: 1.0).",
    )
    parser.add_argument(
        "--social-high-threshold",
        type=float,
        default=50.0,
        help="Social-score threshold for high-social zones (default: 50.0).",
    )
    args = parser.parse_args()

    # Resolve task type: command-line argument has priority, then JSON meta field.
    with open(args.trajectory, "r", encoding="utf-8") as f:
        raw_traj = json.load(f)
    task_type = args.task_type or raw_traj.get("meta", {}).get("task_type")
    if task_type not in ("instruct", "object_goal", "point_goal"):
        parser.error(
            "Task type must be one of 'instruct', 'object_goal', 'point_goal'. "
            "Provide it via --task-type or set 'meta.task_type' in the trajectory JSON."
        )

    project_root = Path(__file__).resolve().parents[2]
    social_path = args.social_zones or project_root / "dataset/chagee/chagee_social.json"
    ref_path = args.reference_tasks or project_root / "dataset/chagee/chagee_task_point_traj.json"

    config = EvalConfig(
        success_threshold_m=args.success_threshold,
        social_high_threshold=args.social_high_threshold,
    )

    episode = load_recorded_trajectory(args.trajectory)

    if task_type == "instruct":
        refs = load_reference_tasks(ref_path)
        metrics = InstructEvaluator(config).evaluate(episode, refs)
    elif task_type == "object_goal":
        metrics = ObjectGoalEvaluator(config).evaluate(episode)
    else:  # point_goal
        zones = load_social_zones(social_path)
        refs = load_reference_tasks(ref_path)
        metrics = PointGoalEvaluator(zones, config).evaluate(episode, refs)

    result = {
        "episode_id": episode.episode_id,
        "start_name": episode.start_name,
        "goal_name": episode.goal_name,
        "instruction": episode.instruction,
        "task_type": task_type,
        "metrics": metrics.to_dict(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
