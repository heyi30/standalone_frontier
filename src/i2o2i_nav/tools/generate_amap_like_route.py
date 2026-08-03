#!/usr/bin/env python3
"""Generate an AMap-like route JSON for SocialNav from a reference trajectory.

This tool is migrated from
``/home/ps/workspace/szj/VLN/I2O2I/assets/scenes/chagee/trajectory/generate_amap_like_route.py``.
It consumes the trajectory points stored in ``chagee_task_point_traj.json`` (or any
reference-trajectory JSON with the same schema) and produces the AMap-like route
JSON that ``SocialNavPolicy`` expects.

Trajectory lookup semantics:

* The reference JSON is a list of objects with ``start_name``, ``goal_name``,
  ``start_pose`` (x, y, z), ``goal_pose`` (x, y, z), and ``trajectory`` (list of
  [x, y, z] points).
* Lookup is keyed by ``(start_name, goal_name)``.
* If the direct key is missing, the tool tries ``(goal_name, start_name)`` and
  reverses the trajectory so the route still goes from ``start_name`` to
  ``goal_name``.
* Yaw for each point is computed from the tangent direction to the next point.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PoseSample:
    x: float
    y: float
    z: float
    yaw_deg: float
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


Point3D = Tuple[float, float, float]
Point2D = Tuple[float, float]


def normalize_degrees(angle: float) -> float:
    return angle % 360.0


def distance_xy(a: Point2D | Point3D | PoseSample, b: Point2D | Point3D | PoseSample) -> float:
    ax, ay = (a.x, a.y) if isinstance(a, PoseSample) else (a[0], a[1])
    bx, by = (b.x, b.y) if isinstance(b, PoseSample) else (b[0], b[1])
    return math.hypot(bx - ax, by - ay)


def cumulative_distances(points: Sequence[Point2D]) -> List[float]:
    dists = [0.0]
    for prev, cur in zip(points[:-1], points[1:]):
        dists.append(dists[-1] + distance_xy(prev, cur))
    return dists


def resample_polyline(points: Sequence[Point2D], interval_m: float) -> List[List[float]]:
    if interval_m <= 0:
        return [[round(x, 3), round(y, 3)] for x, y in points]

    cum = cumulative_distances(list(points))
    total = cum[-1]
    targets = [0.0]
    value = interval_m
    while value < total:
        targets.append(value)
        value += interval_m
    targets.append(total)

    out: List[List[float]] = []
    seg_idx = 0
    for target in targets:
        while seg_idx + 1 < len(cum) and cum[seg_idx + 1] < target:
            seg_idx += 1
        if seg_idx + 1 >= len(points):
            x, y = points[-1]
        else:
            seg_start = cum[seg_idx]
            seg_end = cum[seg_idx + 1]
            ratio = 0.0 if seg_end <= seg_start else (target - seg_start) / (seg_end - seg_start)
            x0, y0 = points[seg_idx]
            x1, y1 = points[seg_idx + 1]
            x = x0 + ratio * (x1 - x0)
            y = y0 + ratio * (y1 - y0)
        rounded = [round(x, 3), round(y, 3)]
        if not out or out[-1] != rounded:
            out.append(rounded)
    return out


def bearing_degrees(a: Point2D, b: Point2D) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    # I2O2I world frame: 0 deg is +x, 90 deg is +y.
    return normalize_degrees(math.degrees(math.atan2(dy, dx)))


def orientation_name(bearing: float) -> str:
    dirs = [
        ("East", 0.0),
        ("Northeast", 45.0),
        ("North", 90.0),
        ("Northwest", 135.0),
        ("West", 180.0),
        ("Southwest", 225.0),
        ("South", 270.0),
        ("Southeast", 315.0),
    ]
    return min(dirs, key=lambda item: abs(((bearing - item[1] + 180.0) % 360.0) - 180.0))[0]


def turn_action(prev_bearing: float | None, cur_bearing: float) -> str:
    if prev_bearing is None:
        return "start"
    delta = ((cur_bearing - prev_bearing + 180.0) % 360.0) - 180.0
    if abs(delta) < 25.0:
        return "straight"
    if delta > 0:
        return "turn_left"
    return "turn_right"


def polyline_string(points: Sequence[Sequence[float]]) -> str:
    return ";".join(f"{x:.3f},{y:.3f}" for x, y in points)


def instruction_for_action(index: int, action: str, distance_m: float) -> str:
    if action == "start":
        return f"Start route segment {index}, continue for {distance_m:.1f} meters."
    if action == "straight":
        return f"Continue straight for {distance_m:.1f} meters."
    if action == "turn_left":
        return f"Turn left and continue for {distance_m:.1f} meters."
    if action == "turn_right":
        return f"Turn right and continue for {distance_m:.1f} meters."
    return f"Continue for {distance_m:.1f} meters."


def compute_tangent_yaws(points: Sequence[Point3D]) -> List[float]:
    """Compute yaw (degrees) for each point from the tangent to the next point.

    For the last point the tangent of the previous segment is reused so the
    trajectory does not end with an arbitrary heading.
    """
    if len(points) < 2:
        return [0.0] * len(points)

    yaws: List[float] = []
    for i in range(len(points) - 1):
        yaws.append(bearing_degrees(points[i], points[i + 1]))
    yaws.append(yaws[-1])
    return yaws


def points_to_pose_samples(points: Sequence[Point3D]) -> List[PoseSample]:
    """Convert trajectory points to PoseSamples with tangent-based yaw."""
    yaws = compute_tangent_yaws(points)
    return [
        PoseSample(
            x=float(pt[0]),
            y=float(pt[1]),
            z=float(pt[2]),
            yaw_deg=yaw,
            pitch_deg=0.0,
            roll_deg=0.0,
        )
        for pt, yaw in zip(points, yaws)
    ]


def build_steps(
    sampled_points: Sequence[Point2D],
    resampled_points: Sequence[Sequence[float]],
    speed_mps: float,
) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    prev_bearing: Optional[float] = None
    for index, (start, end) in enumerate(zip(sampled_points[:-1], sampled_points[1:]), start=1):
        segment_distance = distance_xy(start, end)
        bearing = bearing_degrees(start, end)
        action = turn_action(prev_bearing, bearing)
        prev_bearing = bearing
        segment_polyline = resample_polyline([start, end], interval_m=2.0)
        steps.append(
            {
                "step_index": index - 1,
                "instruction": instruction_for_action(index, action, segment_distance),
                "orientation": orientation_name(bearing),
                "bearing_deg": round(bearing, 3),
                "road": f"sim_sidewalk_{index:02d}",
                "distance": round(segment_distance, 3),
                "duration": round(segment_distance / speed_mps, 1),
                "polyline": polyline_string(segment_polyline),
                "polyline_world": segment_polyline,
                "action": action,
                "assistant_action": "keep_left_on_sidewalk",
                "walk_type": "sidewalk",
            }
        )
    if steps:
        steps[-1]["assistant_action"] = "arrive_destination"
    return steps


def difficulty_label(length_m: float, steps: Sequence[Dict[str, Any]]) -> str:
    turns = sum(1 for step in steps if step["action"] in {"turn_left", "turn_right"})
    if length_m < 50 and turns <= 2:
        return "easy"
    if length_m < 150 and turns <= 5:
        return "medium"
    return "hard"


def build_route(
    path_samples: Sequence[PoseSample],
    target: PoseSample,
    route_id: str,
    scene_id: str,
    source_file: str,
    subgoal_interval_m: float,
    dense_interval_m: float,
    speed_mps: float,
) -> Dict[str, Any]:
    all_samples = list(path_samples) + [target]
    sampled_xy = [(sample.x, sample.y) for sample in all_samples]
    route_polyline = [[round(x, 3), round(y, 3)] for x, y in sampled_xy]
    dense_polyline = resample_polyline(sampled_xy, dense_interval_m)
    subgoals = resample_polyline(sampled_xy, subgoal_interval_m)
    dists = cumulative_distances(sampled_xy)
    length_m = dists[-1]
    steps = build_steps(sampled_xy, dense_polyline, speed_mps)

    start = path_samples[0]
    goal = target
    route = {
        "status": "1",
        "info": "OK",
        "infocode": "10000",
        "count": "1",
        "metadata": {
            "schema": "amap_like_route_v1",
            "note": f"Synthetic AMap-like route generated from reference trajectory; coordinates are I2O2I world meters (x=front, y=left), not WGS84.",
            "source_file": source_file,
            "coordinate_frame": "i2o2i_meters",
            "scene_id": scene_id,
            "route_id": route_id,
            "speed_mps": speed_mps,
        },
        "route": {
            "origin": f"{start.x:.3f},{start.y:.3f}",
            "destination": f"{goal.x:.3f},{goal.y:.3f}",
            "origin_world": [round(start.x, 3), round(start.y, 3), round(start.z, 3)],
            "destination_world": [round(goal.x, 3), round(goal.y, 3), round(goal.z, 3)],
            "taxi_cost": "0",
            "paths": [
                {
                    "path_id": route_id,
                    "distance": round(length_m, 3),
                    "duration": round(length_m / speed_mps, 1),
                    "strategy": "simulated_pedestrian_route",
                    "restriction": "0",
                    "tolls": "0",
                    "traffic_lights": "0",
                    "steps": steps,
                }
            ],
        },
        "d2d_route": {
            "route_id": route_id,
            "source": "reference_trajectory_to_amap_like",
            "scene_id": scene_id,
            "start_world": [round(start.x, 3), round(start.y, 3)],
            "goal_world": [round(goal.x, 3), round(goal.y, 3)],
            "route_polyline_world": route_polyline,
            "dense_polyline_world": dense_polyline,
            "subgoals_world": subgoals,
            "route_tags": ["sidewalk", "reference_trajectory", "amap_like"],
            "length_m": round(length_m, 3),
            "num_turns": sum(1 for step in steps if step["action"] in {"turn_left", "turn_right"}),
            "difficulty": difficulty_label(length_m, steps),
            "license": "local_research_only",
        },
        "local_trace": {
            "frame": "i2o2i_meters",
            "points": route_polyline,
        },
        "raw_samples": {
            "path": [
                {
                    "position": [sample.x, sample.y, sample.z],
                    "rotation_deg": [sample.roll_deg, sample.pitch_deg, sample.yaw_deg],
                    "yaw_deg_normalized": round(normalize_degrees(sample.yaw_deg), 3),
                }
                for sample in path_samples
            ],
            "target": {
                "position": [target.x, target.y, target.z],
                "rotation_deg": [target.roll_deg, target.pitch_deg, target.yaw_deg],
                "yaw_deg_normalized": round(normalize_degrees(target.yaw_deg), 3),
            },
        },
    }
    return route


# ---------------------------------------------------------------------------
# Reference-trajectory lookup and high-level generation API
# ---------------------------------------------------------------------------


def load_reference_trajectory(
    refs_path: Path,
    start_name: str,
    goal_name: str,
) -> Tuple[List[Point3D], Point3D]:
    """Load trajectory points and goal from a reference JSON.

    Returns ``(trajectory_points, goal_point)`` in the direction
    ``start_name -> goal_name``. If the direct key is missing, the function
    tries ``goal_name -> start_name`` and reverses the trajectory.

    The first trajectory point uses the z coordinate of the pose named by
    ``start_name`` (the record's ``start_pose`` for a direct match, or its
    ``goal_pose`` for a reversed match). Only that first point is adjusted.

    Raises:
        KeyError: If neither direction exists in the reference file.
    """
    with refs_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    items: Dict[Tuple[str, str], Dict[str, Any]] = {
        (item["start_name"], item["goal_name"]): item for item in raw
    }

    def to_points(item: Dict[str, Any]) -> List[Point3D]:
        traj = [[float(p[0]), float(p[1]), float(p[2])] for p in item["trajectory"]]
        return traj

    key = (start_name, goal_name)
    if key in items:
        item = items[key]
        traj = to_points(item)
        # start_name names this record's start_pose. Only the task's first
        # trajectory point inherits that named pose's z coordinate.
        if traj:
            traj[0][2] = float(item["start_pose"][2])
        goal = tuple(float(x) for x in item["goal_pose"][:3])
        return traj, goal

    reverse_key = (goal_name, start_name)
    if reverse_key in items:
        item = items[reverse_key]
        reversed_traj = list(reversed(to_points(item)))
        # start_name names this record's goal_pose after reversal (for example,
        # vending_machine in a chagee_door -> vending_machine record). Only the
        # reversed task's first point inherits that named pose's z coordinate.
        if reversed_traj:
            reversed_traj[0][2] = float(item["goal_pose"][2])
        new_goal = tuple(float(x) for x in item["start_pose"][:3])
        return reversed_traj, new_goal

    raise KeyError(
        f"No reference trajectory for ({start_name}, {goal_name}) or reversed in {refs_path}"
    )


def generate_route_from_reference(
    refs_path: Path,
    start_name: str,
    goal_name: str,
    scene_id: str,
    *,
    subgoal_interval_m: float = 5.0,
    dense_interval_m: float = 1.0,
    speed_mps: float = 1.2,
) -> Dict[str, Any]:
    """Generate an AMap-like route from a reference trajectory entry."""
    trajectory, goal = load_reference_trajectory(refs_path, start_name, goal_name)
    path_samples = points_to_pose_samples(trajectory)
    target = PoseSample(
        x=float(goal[0]),
        y=float(goal[1]),
        z=float(goal[2]),
        yaw_deg=bearing_degrees(
            (path_samples[-1].x, path_samples[-1].y),
            (path_samples[-1].x, path_samples[-1].y),
        )
        if path_samples
        else 0.0,
    )
    route_id = f"{scene_id}_{start_name}_{goal_name}"
    return build_route(
        path_samples=path_samples,
        target=target,
        route_id=route_id,
        scene_id=scene_id,
        source_file=refs_path.name,
        subgoal_interval_m=subgoal_interval_m,
        dense_interval_m=dense_interval_m,
        speed_mps=speed_mps,
    )


def route_file_name(scene_id: str, start_name: str, goal_name: str) -> str:
    """Return ``{scene_id}_{start_name}_{goal_name}.json``."""
    return f"{scene_id}_{start_name}_{goal_name}.json"


def generate_or_load_socialnav_route(
    refs_path: Path,
    start_name: str,
    goal_name: str,
    scene_id: str,
    output_dir: Path,
    *,
    subgoal_interval_m: float = 5.0,
    dense_interval_m: float = 1.0,
    speed_mps: float = 1.2,
    force_regenerate: bool = False,
) -> Path:
    """Return the path to an AMap-like route JSON, generating it if needed.

    The output file is written to ``output_dir / {scene_id}_{start_name}_{goal_name}.json``.
    If the file already exists and ``force_regenerate`` is False, the cached file is
    returned without re-conversion.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / route_file_name(scene_id, start_name, goal_name)

    if out_path.exists() and not force_regenerate:
        print(f"[route] using cached route: {out_path}", flush=True)
        return out_path

    route = generate_route_from_reference(
        refs_path=refs_path,
        start_name=start_name,
        goal_name=goal_name,
        scene_id=scene_id,
        subgoal_interval_m=subgoal_interval_m,
        dense_interval_m=dense_interval_m,
        speed_mps=speed_mps,
    )
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(route, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(
        f"[route] generated {out_path} length_m={route['d2d_route']['length_m']:.3f} "
        f"subgoals={len(route['d2d_route']['subgoals_world'])}",
        flush=True,
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI (retained for standalone use)
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert a reference trajectory JSON entry to an AMap-like route JSON."
    )
    parser.add_argument(
        "--refs",
        type=str,
        default="dataset/chagee/chagee_task_point_traj.json",
        help="Reference trajectory JSON (list of start/goal/trajectory entries).",
    )
    parser.add_argument("--start-name", type=str, required=True)
    parser.add_argument("--goal-name", type=str, required=True)
    parser.add_argument("--scene-id", type=str, default="chagee")
    parser.add_argument("--output-dir", type=str, default="out/routes")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--subgoal-interval-m", type=float, default=5.0)
    parser.add_argument("--dense-interval-m", type=float, default=1.0)
    parser.add_argument("--speed-mps", type=float, default=1.2)
    parser.add_argument("--force", action="store_true", help="Overwrite existing route file.")
    args = parser.parse_args()

    refs_path = Path(args.refs)
    output_dir = Path(args.output_dir) / args.scene_id
    out_path = generate_or_load_socialnav_route(
        refs_path=refs_path,
        start_name=args.start_name,
        goal_name=args.goal_name,
        scene_id=args.scene_id,
        output_dir=output_dir,
        subgoal_interval_m=args.subgoal_interval_m,
        dense_interval_m=args.dense_interval_m,
        speed_mps=args.speed_mps,
        force_regenerate=args.force,
    )
    if args.output:
        explicit_out = Path(args.output)
        explicit_out.parent.mkdir(parents=True, exist_ok=True)
        explicit_out.write_text(out_path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[route] copied to {explicit_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
