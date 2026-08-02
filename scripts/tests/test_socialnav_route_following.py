#!/usr/bin/env python3
"""Run a SocialNav-only route-following smoke test with evaluation output."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2o2i_nav.common.types import (  # noqa: E402
    BuildingState,
    DomainState,
    LocationState,
    SkillRequest,
    WorkflowPhase,
)
from i2o2i_nav.control.local_controller import LocalController  # noqa: E402
from i2o2i_nav.policy.registry import create_policy  # noqa: E402
from i2o2i_nav.recording.evaluater import (  # noqa: E402
    EpisodeTrajectory,
    EvalConfig,
    InstructEvaluator,
    ObjectGoalEvaluator,
    PointGoalEvaluator,
    TrajectoryPoint,
    load_reference_tasks,
    load_social_zones,
    path_length,
    record_trajectory,
)
from i2o2i_nav.recording.frame_recorder import FrameRecorder  # noqa: E402
from i2o2i_nav.recording.video_recorder import VideoRecorder  # noqa: E402
from i2o2i_nav.sim.factory import create_simulator  # noqa: E402


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_jsonl(path: Path, event_type: str, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    event = {"event_type": event_type, "timestamp": time.time(), "data": payload}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def resolve_target_xy(task_config: Dict[str, Any]) -> Optional[tuple[float, float]]:
    target = task_config.get("target_xy")
    if target is not None:
        return (float(target[0]), float(target[1]))
    target_pose = task_config.get("target_pose")
    if target_pose is not None:
        return (float(target_pose["x"]), float(target_pose["y"]))
    goal = task_config.get("goal_xyz")
    if goal is not None:
        return (float(goal[0]), float(goal[1]))
    return None


def build_location_state(task_config: Dict[str, Any]) -> LocationState:
    sim_cfg = task_config.get("sim", {})
    try:
        domain = DomainState(sim_cfg.get("env_kind", "unknown"))
    except ValueError:
        domain = DomainState.UNKNOWN
    try:
        building = BuildingState(sim_cfg.get("building_hint", "unknown"))
    except ValueError:
        building = BuildingState.UNKNOWN
    return LocationState(
        domain_state=domain,
        building_state=building,
        floor_state=str(sim_cfg.get("floor_hint", "unknown")),
        place_state=str(sim_cfg.get("place_hint", "unknown")),
        workflow_phase=WorkflowPhase.OUTDOOR_ROUTE,
    )


def controller_dt_from_sim_config(sim_config: Dict[str, Any]) -> float:
    controller_dt = sim_config.get("controller_dt")
    if controller_dt is not None and float(controller_dt) > 0.0:
        return float(controller_dt)
    controller_hz = max(float(sim_config.get("controller_hz", 10.0)), 1e-6)
    return 1.0 / controller_hz


def vln_execution_steps_from_sim_config(sim_config: Dict[str, Any]) -> int:
    dt = controller_dt_from_sim_config(sim_config)
    return max(1, int(round(1.0 / max(dt, 1e-6))))


def command_to_dict(command: Any) -> Dict[str, Any]:
    return command.to_dict() if hasattr(command, "to_dict") else {}


def pose_to_dict(obs: Any) -> Dict[str, Any]:
    pose = obs.pose
    return {
        "x": float(pose.x),
        "y": float(pose.y),
        "yaw": float(pose.yaw),
        "z": float(obs.metadata.get("z", 0.0)),
        "yaw_deg": float(math.degrees(pose.yaw)),
    }


def distance_to_target_xy(obs: Any, target_xy: Optional[tuple[float, float]]) -> Optional[float]:
    if target_xy is None:
        return None
    return float(math.hypot(float(obs.pose.x) - target_xy[0], float(obs.pose.y) - target_xy[1]))


def run_socialnav_like_kimi(task_config: Dict[str, Any], out_dir: Path, max_steps: int) -> Dict[str, Any]:
    trace_path = out_dir / "trace.jsonl"
    report_path = out_dir / "analysis_report.md"
    frame_recorder = FrameRecorder(out_dir, save_images=True)
    frames: list[Any] = []

    sim_config = task_config.get("sim", {"backend": "mock"})
    controller_dt_sec = controller_dt_from_sim_config(sim_config)
    vln_execution_steps = vln_execution_steps_from_sim_config(sim_config)
    target_xy = resolve_target_xy(task_config)
    goal_threshold = float(task_config.get("goal_threshold", task_config.get("success_distance_m", 0.5)))

    skill = create_policy("socialnav", task_config["skill"])
    controller = LocalController(task_config.get("controller", {}))
    sim = create_simulator(sim_config)
    step = 0
    success = False
    failure_type = "none"
    stop_reason = ""
    last_response: Dict[str, Any] = {}
    final_pose: Dict[str, Any] = {}
    skill_calls = 0

    try:
        skill.reset()
        episode_cfg = {
            "scene_id": task_config.get("scene_id", "unknown"),
            "start_pose": task_config.get("start_pose", {}),
            "goal_xyz": task_config.get("goal_xyz"),
        }
        obs = sim.reset(episode_cfg)
        frame_recorder.record(obs.rgb_front, obs.step, prefix="front")
        frames.append(obs.rgb_front.copy())
        write_jsonl(trace_path, "episode_start", {"episode_cfg": episode_cfg})
        write_jsonl(
            trace_path,
            "step_start",
            {"step": step, "pose": obs.pose.to_dict(), "metadata": dict(obs.metadata or {})},
        )

        while step < int(max_steps):
            dist = distance_to_target_xy(obs, target_xy)
            if dist is not None and dist <= goal_threshold:
                success = True
                stop_reason = f"distance_to_goal={dist:.3f} <= threshold={goal_threshold:.3f}"
                break

            request = SkillRequest(
                instruction=str(task_config.get("instruction", "")),
                observation=obs.copy(),
                location_state=build_location_state(task_config),
                target_xy=target_xy,
                target_building=str(task_config.get("target_building", "")),
                target_poi=str(task_config.get("target_poi", "")),
                metadata={
                    "step": step,
                    "active_vln": "socialnav",
                    "goal_xyz": task_config.get("goal_xyz"),
                    "target_xy": target_xy,
                },
            )
            print(
                f"[vln:socialnav] request step={step} pose=({obs.pose.x:.3f},{obs.pose.y:.3f},{obs.pose.yaw:.3f}) "
                f"target_xy={target_xy}",
                flush=True,
            )
            response = skill.act(request)
            skill_calls += 1
            last_response = response.to_dict()
            if response.service_error:
                failure_type = "service_error"
                stop_reason = response.service_error
                break

            command = controller.update(response)
            print(
                f"[vln:socialnav] response stop={response.stop} arrive={response.arrive_pred:.3f} "
                f"waypoints={len(response.waypoint_plan)} reason={response.reason}",
                flush=True,
            )
            print(f"[vln:socialnav] command={command_to_dict(command)}", flush=True)

            remaining_steps = int(max_steps) - step
            steps_to_execute = min(max(remaining_steps, 0), vln_execution_steps)
            if response.stop:
                steps_to_execute = min(max(remaining_steps, 0), 1)

            start_pose = obs.pose.to_dict()
            for exec_index in range(steps_to_execute):
                obs = sim.step(command)
                step += 1
                frame_recorder.record(obs.rgb_front, obs.step, prefix="front")
                frames.append(obs.rgb_front.copy())
                write_jsonl(
                    trace_path,
                    "step_start",
                    {"step": step, "pose": obs.pose.to_dict(), "metadata": dict(obs.metadata or {})},
                )
                print(
                    f"[vln:socialnav] execute {exec_index + 1}/{steps_to_execute} "
                    f"sim_step={obs.step} pose=({obs.pose.x:.3f},{obs.pose.y:.3f},{obs.pose.yaw:.3f})",
                    flush=True,
                )

            write_jsonl(
                trace_path,
                "vln_step",
                {
                    "step": step - steps_to_execute,
                    "end_step": step,
                    "skill": "socialnav",
                    "pose": start_pose,
                    "end_pose": obs.pose.to_dict(),
                    "target_xy": target_xy,
                    "execution_steps_requested": vln_execution_steps,
                    "execution_steps_executed": steps_to_execute,
                    "controller_dt_sec": controller_dt_sec,
                    "response": response.to_dict(),
                    "command": command_to_dict(command),
                },
            )

            dist = distance_to_target_xy(obs, target_xy)
            if dist is not None and dist <= goal_threshold:
                success = True
                stop_reason = f"distance_to_goal={dist:.3f} <= threshold={goal_threshold:.3f}"
                break
            if response.stop:
                stop_reason = response.reason or "SocialNav requested stop"
                break
        else:
            failure_type = "timeout"
            stop_reason = f"Reached max_steps={max_steps}"

        final_pose = pose_to_dict(obs)
        write_jsonl(
            trace_path,
            "episode_end",
            {"success": success, "failure_type": failure_type, "final_pose": final_pose},
        )
    finally:
        try:
            VideoRecorder(out_dir, fps=10).write_video(frames, "video.mp4")
        finally:
            skill.close()
            sim.close()

    if not success and failure_type == "none":
        failure_type = "skill_stop" if stop_reason else "unknown"
    report_lines = [
        "# SocialNav Route Following Report",
        "",
        f"- Success: {success}",
        f"- Failure Type: {failure_type}",
        f"- Stop Reason: {stop_reason}",
        f"- Steps: {step}",
        f"- Skill Calls: {skill_calls}",
        f"- VLN Execution Steps Per Request: {vln_execution_steps}",
        f"- Controller dt: {controller_dt_sec}",
        f"- Trace: {trace_path}",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "episode_id": str(task_config.get("episode_id", out_dir.name)),
        "success": success,
        "failure_type": failure_type,
        "stop_reason": stop_reason,
        "num_steps": step,
        "num_skill_calls": skill_calls,
        "last_response": last_response,
        "controller_dt_sec": controller_dt_sec,
        "vln_execution_steps_per_request": vln_execution_steps,
        "trace_path": str(trace_path),
        "report_path": str(report_path),
        "final_pose": final_pose,
    }


def check_service(server_url: str) -> None:
    url = f"{server_url.rstrip('/')}/health"
    try:
        resp = requests.get(url, timeout=5.0)
        resp.raise_for_status()
        print(f"[health] SocialNav: {resp.status_code} {resp.text[:300]}", flush=True)
    except Exception as exc:
        raise RuntimeError(f"SocialNav service is not ready at {url}: {exc}") from exc


def find_reference_record(refs_path: Path, start_name: str, goal_name: str) -> Dict[str, Any]:
    with refs_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    for item in raw:
        if str(item.get("start_name")) == start_name and str(item.get("goal_name")) == goal_name:
            return item
    raise KeyError(f"No reference task for start_name={start_name}, goal_name={goal_name} in {refs_path}")


def write_reference_route(route_path: Path, ref_record: Dict[str, Any]) -> Path:
    """Write a route JSON in the schema consumed by SocialNavPolicy."""
    start_pose = tuple(float(v) for v in ref_record["start_pose"][:3])
    goal_pose = tuple(float(v) for v in ref_record["goal_pose"][:3])
    points = [[float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0] for p in ref_record.get("trajectory", [])]
    if not points:
        points = [
            [float(start_pose[0]), float(start_pose[1]), float(start_pose[2])],
            [float(goal_pose[0]), float(goal_pose[1]), float(goal_pose[2])],
        ]
    payload = {
        "route": {
            "origin_world": list(start_pose),
            "destination_world": list(goal_pose),
            "paths": [
                {
                    "steps": [
                        {
                            "polyline_world": points,
                        }
                    ]
                }
            ],
        },
        "d2d_route": {
            "start_world": list(start_pose),
            "goal_world": list(goal_pose),
            "dense_polyline_world": points,
            "subgoals_world": points,
        },
    }
    route_path.parent.mkdir(parents=True, exist_ok=True)
    route_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return route_path


def apply_reference_task(task_config: Dict[str, Any], args: argparse.Namespace, out_dir: Path) -> Optional[Any]:
    if args.start_name == "unknown" and args.goal_name == "unknown":
        return None
    if args.start_name == "unknown" or args.goal_name == "unknown":
        raise ValueError("--start-name and --goal-name must be provided together")

    refs_path = Path(args.refs)
    refs = load_reference_tasks(refs_path)
    key = (args.start_name, args.goal_name)
    if key not in refs:
        raise KeyError(f"No reference task for start_name={args.start_name}, goal_name={args.goal_name} in {refs_path}")

    ref = refs[key]
    ref_record = find_reference_record(refs_path, args.start_name, args.goal_name)
    start_pose = task_config.setdefault("start_pose", {})
    start_pose["x"] = float(ref.start_pose[0])
    start_pose["y"] = float(ref.start_pose[1])
    if args.use_ref_z:
        start_pose["z"] = float(ref.start_pose[2])
    else:
        start_pose.pop("z", None)
    start_pose.setdefault("yaw", 0.0)

    task_config["goal_xyz"] = [float(ref.goal_pose[0]), float(ref.goal_pose[1]), float(ref.goal_pose[2])]
    task_config["target_xy"] = [float(ref.goal_pose[0]), float(ref.goal_pose[1])]
    task_config["goal_name"] = args.goal_name

    route_path = write_reference_route(out_dir / "socialnav_route_from_refs.json", ref_record)
    task_config["amap_route_path"] = str(route_path)
    task_config.setdefault("skill", {})["amap_route_path"] = str(route_path)
    z_source = "reference" if args.use_ref_z else "sim.camera.height_m"
    print(f"[refs] start_xy=({ref.start_pose[0]}, {ref.start_pose[1]}) goal={ref.goal_pose} z_source={z_source} route={route_path}", flush=True)
    return ref


def trajectory_from_trace(trace_path: Path, fallback_z: float) -> list[TrajectoryPoint]:
    points: list[TrajectoryPoint] = []
    if not trace_path.exists():
        return points
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            event_type = event.get("event_type")
            data = event.get("data", {})
            if event_type == "step_start":
                pose = data.get("pose", {})
                metadata = data.get("metadata", {})
                points.append(
                    TrajectoryPoint(
                        x=float(pose.get("x", 0.0)),
                        y=float(pose.get("y", 0.0)),
                        z=float(metadata.get("z", fallback_z)),
                        timestamp=float(event.get("timestamp", 0.0)),
                    )
                )
            elif event_type == "episode_end":
                pose = data.get("final_pose", {})
                if pose:
                    last_xy = (points[-1].x, points[-1].y) if points else None
                    current_xy = (float(pose.get("x", 0.0)), float(pose.get("y", 0.0)))
                    if last_xy != current_xy:
                        points.append(
                            TrajectoryPoint(
                                x=current_xy[0],
                                y=current_xy[1],
                                z=float(pose.get("z", fallback_z)),
                                timestamp=float(event.get("timestamp", 0.0)),
                            )
                        )
    return points


def goal_pose_from_task(task_config: Dict[str, Any]) -> tuple[float, float, float]:
    goal = task_config.get("goal_xyz")
    if goal is not None and len(goal) >= 3:
        return (float(goal[0]), float(goal[1]), float(goal[2]))
    target = task_config.get("target_xy") or [0.0, 0.0]
    z = float(task_config.get("start_pose", {}).get("z", 0.0))
    return (float(target[0]), float(target[1]), z)


def write_evaluation(
    *,
    out_dir: Path,
    task_config: Dict[str, Any],
    summary: Dict[str, Any],
    points: list[TrajectoryPoint],
    args: argparse.Namespace,
) -> Path:
    goal_pose = goal_pose_from_task(task_config)
    episode = EpisodeTrajectory(
        episode_id=str(task_config.get("episode_id", out_dir.name)),
        start_name=args.start_name,
        goal_name=args.goal_name,
        goal_pose=goal_pose,
        points=tuple(points),
        instruction=str(task_config.get("instruction", "")),
    )
    threshold = float(args.success_threshold_m or task_config.get("success_distance_m", task_config.get("goal_threshold", 1.0)))
    config = EvalConfig(success_threshold_m=threshold, social_high_threshold=float(args.social_high_threshold))

    metrics: Dict[str, Any] = {
        "episode_id": episode.episode_id,
        "start_name": episode.start_name,
        "goal_name": episode.goal_name,
        "goal_pose": list(goal_pose),
        "success_threshold_m": threshold,
        "num_points": len(points),
        "path_length_m": path_length(points),
        "runner_summary": summary,
    }
    errors: Dict[str, str] = {}

    try:
        metrics["object_goal"] = ObjectGoalEvaluator(config).evaluate(episode).to_dict()
    except Exception as exc:
        errors["object_goal"] = str(exc)

    try:
        refs = load_reference_tasks(args.refs)
        metrics["instruct"] = InstructEvaluator(config).evaluate(episode, refs).to_dict()
    except Exception as exc:
        errors["instruct"] = str(exc)

    try:
        zones = load_social_zones(args.social)
        refs = load_reference_tasks(args.refs)
        metrics["point_goal"] = PointGoalEvaluator(zones, config).evaluate(episode, refs).to_dict()
    except Exception as exc:
        errors["point_goal"] = str(exc)

    if errors:
        metrics["evaluation_errors"] = errors

    path = out_dir / "evaluation.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def fallback_z_from_task(task_config: Dict[str, Any]) -> float:
    start_pose = task_config.get("start_pose", {})
    if "z" in start_pose:
        return float(start_pose["z"])
    return float(task_config.get("sim", {}).get("camera", {}).get("height_m", 0.0))


def finalize_outputs(
    *,
    out_dir: Path,
    task_config: Dict[str, Any],
    summary: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    points = trajectory_from_trace(out_dir / "trace.jsonl", fallback_z=fallback_z_from_task(task_config))
    trajectory_path = record_trajectory(
        points,
        out_dir / "trajectory.json",
        episode_id=str(task_config.get("episode_id", out_dir.name)),
        start_name=args.start_name,
        goal_name=args.goal_name,
        goal_pose=goal_pose_from_task(task_config),
        instruction=str(task_config.get("instruction", "")),
    )
    evaluation_path = write_evaluation(
        out_dir=out_dir,
        task_config=task_config,
        summary=summary,
        points=points,
        args=args,
    )
    summary["trajectory_path"] = str(trajectory_path)
    summary["evaluation_path"] = str(evaluation_path)
    summary["num_trajectory_points"] = len(points)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SocialNav-only route following and write evaluation JSON")
    parser.add_argument("--task", default=str(PROJECT_ROOT / "configs/tasks/single_policy/skill_socialnav_route_following.yaml"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "out/tests/socialnav_route_following/latest"))
    parser.add_argument("--max-steps", type=int, default=11000)
    parser.add_argument("--socialnav-url", default="http://127.0.0.1:8000")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start-name", default="unknown")
    parser.add_argument("--goal-name", default="unknown")
    parser.add_argument("--use-ref-z", action="store_true", help="Use reference start_pose z instead of sim.camera.height_m.")
    parser.add_argument("--refs", default=str(PROJECT_ROOT / "dataset/chagee/chagee_task_point_traj.json"))
    parser.add_argument("--social", default=str(PROJECT_ROOT / "dataset/chagee/chagee_social.json"))
    parser.add_argument("--success-threshold-m", type=float, default=None)
    parser.add_argument("--social-high-threshold", type=float, default=50.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_config = load_yaml(Path(args.task))
    task_config["phase"] = "outdoor_route"
    task_config.setdefault("skill", {})["server_url"] = args.socialnav_url.rstrip("/")
    if args.gpu is not None:
        task_config.setdefault("sim", {})["gpu_id"] = int(args.gpu)
    if args.headless:
        task_config.setdefault("sim", {})["headless"] = True

    apply_reference_task(task_config, args, out_dir)
    check_service(args.socialnav_url)

    summary: Dict[str, Any] = {
        "episode_id": str(task_config.get("episode_id", out_dir.name)),
        "success": False,
        "failure_type": "not_started",
        "interrupted": False,
        "trace_path": str(out_dir / "trace.jsonl"),
        "report_path": str(out_dir / "analysis_report.md"),
    }
    try:
        summary = run_socialnav_like_kimi(task_config, out_dir, max_steps=args.max_steps)
    except KeyboardInterrupt:
        print("[interrupt] Ctrl+C received; writing partial trajectory/evaluation JSON.", flush=True)
        summary.update(
            {
                "success": False,
                "failure_type": "interrupted",
                "interrupted": True,
            }
        )

    summary = finalize_outputs(out_dir=out_dir, task_config=task_config, summary=summary, args=args)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if summary.get("interrupted"):
        return 130
    return 0 if summary.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
