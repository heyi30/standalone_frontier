#!/usr/bin/env python3
"""Command-line evaluator for a recorded agent trajectory.

Loads an agent trajectory produced by ``i2o2i_nav.recording.evaluater.record_trajectory``
and evaluates it with one of the three task-type evaluators.

Examples:

    PYTHONPATH=src python scripts/tools/evaluate_trajectory.py \\
        --traj out/ep001/trajectory.json \\
        --social dataset/chagee/chagee_social.json \\
        --refs dataset/chagee/chagee_task_point_traj.json \\
        --task-type point_goal

    PYTHONPATH=src python scripts/tools/evaluate_trajectory.py \\
        --traj out/ep001/trajectory.json \\
        --refs dataset/chagee/chagee_task_point_traj.json \\
        --task-type instruct \\
        --success-threshold 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from i2o2i_nav.recording.evaluater import (
    EvalConfig,
    InstructEvaluator,
    ObjectGoalEvaluator,
    PointGoalEvaluator,
    load_recorded_trajectory,
    load_reference_tasks,
    load_social_zones,
)


SUPPORTED_TASK_TYPES = {"instruct", "object_goal", "point_goal"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a recorded agent trajectory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
task-type choices:
  instruct     -> NE, OS, SR, SPL
  object_goal  -> OS, SR
  point_goal   -> SS, DCR, TCR, SPL
        """.strip(),
    )
    parser.add_argument(
        "--traj",
        required=True,
        type=Path,
        help="Path to the recorded trajectory JSON file.",
    )
    parser.add_argument(
        "--social",
        type=Path,
        help="Path to chagee_social.json (required for point_goal).",
    )
    parser.add_argument(
        "--refs",
        type=Path,
        help="Path to chagee_task_point_traj.json (required for instruct and point_goal).",
    )
    parser.add_argument(
        "--task-type",
        required=True,
        choices=sorted(SUPPORTED_TASK_TYPES),
        help="Evaluation task type.",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=1.0,
        help="Success threshold in meters (default: 1.0).",
    )
    parser.add_argument(
        "--social-threshold",
        type=float,
        default=50.0,
        help="Social high-score threshold (default: 50.0).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Optional JSON file path to write the result to.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.traj.exists():
        print(f"ERROR: trajectory file not found: {args.traj}", file=sys.stderr)
        return 1

    config = EvalConfig(
        success_threshold_m=args.success_threshold,
        social_high_threshold=args.social_threshold,
    )

    episode = load_recorded_trajectory(args.traj)
    result: dict[str, object]

    if args.task_type == "instruct":
        if args.refs is None:
            print("ERROR: --refs is required for task-type instruct", file=sys.stderr)
            return 1
        refs = load_reference_tasks(args.refs)
        metrics = InstructEvaluator(config).evaluate(episode, refs)
        result = metrics.to_dict()

    elif args.task_type == "object_goal":
        metrics = ObjectGoalEvaluator(config).evaluate(episode)
        result = metrics.to_dict()

    else:  # point_goal
        if args.social is None:
            print("ERROR: --social is required for task-type point_goal", file=sys.stderr)
            return 1
        if args.refs is None:
            print("ERROR: --refs is required for task-type point_goal", file=sys.stderr)
            return 1
        zones = load_social_zones(args.social)
        refs = load_reference_tasks(args.refs)
        metrics = PointGoalEvaluator(zones, config).evaluate(episode, refs)
        result = metrics.to_dict()

    payload = {
        "episode_id": episode.episode_id,
        "task_type": args.task_type,
        "start_name": episode.start_name,
        "goal_name": episode.goal_name,
        "metrics": result,
    }

    output = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"Wrote evaluation result to {args.output}")
    else:
        print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
