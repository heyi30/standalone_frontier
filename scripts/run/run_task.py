#!/usr/bin/env python3
"""Run a single I2O2I task from a YAML config."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

# Ensure src is on path when run with PYTHONPATH=src
project_root = Path(__file__).resolve().parents[2]
src_root = project_root / "src"
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

from i2o2i_nav.agent.i2o2i_agent import I2O2IAgent
from i2o2i_nav.agent.policy_runner import PolicyRunner
from i2o2i_nav.common.logging import get_logger


logger = get_logger("run_task")


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an I2O2I task")
    parser.add_argument("--task", required=True, help="Path to task YAML config")
    parser.add_argument("--mock", action="store_true", help="Force mock simulator")
    parser.add_argument("--out-dir", default="out/runs/run_latest", help="Output directory")
    parser.add_argument("--max-steps", type=int, default=100, help="Max steps")
    parser.add_argument("--ep-override", default="", help="Override episode_id")
    parser.add_argument("--skill-config", default="", help="Override task skill config with this YAML")
    parser.add_argument("--skill-server-url", default="", help="Override task skill.server_url")
    parser.add_argument("--headless", action="store_true", help="Force simulator headless mode")
    parser.add_argument("--gpu", type=int, default=None, help="Override simulator GPU id")
    parser.add_argument("--robot-spawn-pos", type=float, nargs=3, default=None, help="Override start pose x y z")
    parser.add_argument("--robot-spawn-yaw", type=float, default=None, help="Override start yaw in degrees")
    parser.add_argument("--ghost-camera-height", type=float, default=None, help="Override start pose z")
    args = parser.parse_args()

    task_path = Path(args.task)
    task_config = load_yaml(task_path)

    if args.mock:
        task_config.setdefault("sim", {})
        task_config["sim"]["backend"] = "mock"

    if args.headless:
        task_config.setdefault("sim", {})
        task_config["sim"]["headless"] = True
    if args.gpu is not None:
        task_config.setdefault("sim", {})
        task_config["sim"]["gpu_id"] = int(args.gpu)

    if args.skill_config:
        skill_config = load_yaml(Path(args.skill_config))
        task_config["skill"] = skill_config
    if args.skill_server_url:
        task_config.setdefault("skill", {})
        task_config["skill"]["server_url"] = args.skill_server_url

    if args.robot_spawn_pos is not None:
        start_pose = task_config.setdefault("start_pose", {})
        start_pose["x"] = float(args.robot_spawn_pos[0])
        start_pose["y"] = float(args.robot_spawn_pos[1])
        start_pose["z"] = float(args.robot_spawn_pos[2])
    if args.ghost_camera_height is not None:
        task_config.setdefault("start_pose", {})["z"] = float(args.ghost_camera_height)
        task_config.setdefault("sim", {}).setdefault("camera", {})["height_m"] = float(args.ghost_camera_height)
    if args.robot_spawn_yaw is not None:
        task_config.setdefault("start_pose", {})["yaw"] = float(math.radians(args.robot_spawn_yaw))

    if args.ep_override:
        task_config["episode_id"] = args.ep_override
    elif not task_config.get("episode_id"):
        task_config["episode_id"] = task_path.stem

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Task: {task_path}")
    logger.info(f"Out dir: {out_dir}")

    is_workflow_task = "workflows" in task_config or "workflow_plan" in task_config
    if is_workflow_task:
        runner: PolicyRunner | I2O2IAgent = I2O2IAgent(task_config, out_dir)
    else:
        runner = PolicyRunner(task_config, out_dir)

    try:
        summary = runner.run(max_steps=args.max_steps)
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
        return 0 if summary.success else 1
    except Exception as exc:
        logger.exception("Episode failed")
        return 2
    finally:
        runner.close()


if __name__ == "__main__":
    sys.exit(main())
