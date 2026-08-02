#!/usr/bin/env python3
"""Kimi-controlled VLN workflow runner.

This runner replaces the fixed "UniNaVid then SocialNav" sequence with a
Kimi-directed loop. Kimi receives persistent memory plus first/current front
images every N VLN steps and decides which VLN adapter to call next.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = PROJECT_ROOT / "src"
WORKFLOW_PY_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(WORKFLOW_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_PY_ROOT))

from i2o2i_nav.common.types import (  # noqa: E402
    BuildingState,
    DomainState,
    LocationState,
    Pose,
    SkillRequest,
    WorkflowPhase,
)
from i2o2i_nav.control.local_controller import LocalController  # noqa: E402
from i2o2i_nav.recording.evaluater import (  # noqa: E402
    SocialZone,
    TrajectoryPoint,
    load_reference_tasks,
    load_social_zones,
    point_in_polygon,
    record_trajectory,
)
from i2o2i_nav.recording.frame_recorder import FrameRecorder  # noqa: E402
from i2o2i_nav.recording.video_recorder import VideoRecorder  # noqa: E402
from i2o2i_nav.sim.isaac.lidar import load_lidar_config  # noqa: E402
from i2o2i_nav.sim.factory import create_simulator  # noqa: E402
from i2o2i_nav.policy import memory_writer  # noqa: E402
from i2o2i_nav.policy.registry import create_policy  # noqa: E402
from kimi_vln_client import KimiVlnDecisionClient  # noqa: E402

GAMEPAD_SCRIPT = PROJECT_ROOT / "scripts" / "tools" / "launch_isaac_udp_gamepad_camera.py"
SOCIALNAV_KIMI_DISTANCE_FACTOR = 3.0


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_jsonl(path: Path, event_type: str, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"time": time.time(), "event_type": event_type, "data": data}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def check_service(name: str, server_url: str) -> None:
    url = f"{server_url.rstrip('/')}/health"
    try:
        resp = requests.get(url, timeout=5.0)
        resp.raise_for_status()
        print(f"[health] {name}: {resp.status_code} {resp.text[:300]}", flush=True)
    except Exception as exc:
        raise RuntimeError(f"{name} service is not ready at {url}: {exc}") from exc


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


def distance_xy(pose: Pose, target_xy: Optional[tuple[float, float]]) -> Optional[float]:
    if target_xy is None:
        return None
    return float(math.hypot(pose.x - target_xy[0], pose.y - target_xy[1]))


def build_location_state(task_config: Dict[str, Any], skill_name: str) -> LocationState:
    sim_cfg = task_config.get("sim", {})
    phase = WorkflowPhase.OUTDOOR_ROUTE if skill_name == "socialnav" else WorkflowPhase.EXIT_NAV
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
        workflow_phase=phase,
    )


def memory_path(memory_type: str) -> Path:
    return memory_writer._memory_file_path(memory_type)  # type: ignore[attr-defined]


def read_memory(memory_type: str) -> str:
    path = memory_path(memory_type)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def normalize_memory_entries(raw: Any, default_type: str) -> list[tuple[str, str]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [(default_type, raw)] if raw.strip() else []
    if isinstance(raw, dict):
        content = str(raw.get("content", raw.get("text", ""))).strip()
        memory_type = str(raw.get("memory_type", raw.get("type", default_type))).strip() or default_type
        return [(memory_type, content)] if content else []
    if isinstance(raw, list):
        entries: list[tuple[str, str]] = []
        for item in raw:
            entries.extend(normalize_memory_entries(item, default_type))
        return entries
    return []


def write_decision_memory(decision: Dict[str, Any], default_type: str) -> None:
    candidates = [
        decision.get("memory"),
        decision.get("memory_to_write"),
        decision.get("write_memory"),
    ]
    for candidate in candidates:
        for memory_type, content in normalize_memory_entries(candidate, default_type):
            ok, err = memory_writer.write_memory(content, memory_type=memory_type)
            if ok:
                print(f"[memory] wrote {memory_type}: {content}", flush=True)
            else:
                print(f"[memory] write failed for {memory_type}: {err}", flush=True)


def parse_vln_tool(decision: Dict[str, Any]) -> Dict[str, str]:
    raw = decision.get("vln_tool") or decision.get("tool") or {}
    if isinstance(raw, str):
        raw = {"name": raw}
    if not isinstance(raw, dict):
        raw = {}
    name = str(raw.get("name", raw.get("vln", "none"))).lower()
    if name in {"omninav_slow_fast", "omninav-slowfast", "omninav-slow-fast"}:
        name = "omninav_slowfast"
    return {
        "name": name,
        "action": str(raw.get("action", "none")).lower(),
        "reason": str(raw.get("reason", decision.get("reason", ""))),
    }


def command_to_dict(command: Any) -> Dict[str, Any]:
    return command.to_dict() if hasattr(command, "to_dict") else {}


class FrontierPose:
    def __init__(self, *, x: float, y: float, z: float, yaw: float):
        self.x = x
        self.y = y
        self.z = z
        self.yaw = yaw


def frontier_pose_from_observation(obs: Any) -> FrontierPose:
    return FrontierPose(
        x=float(obs.pose.x),
        y=float(obs.pose.y),
        z=float(obs.metadata.get("z", 0.0)),
        yaw=math.degrees(float(obs.pose.yaw)),
    )


def load_gamepad_helpers() -> Any:
    spec = importlib.util.spec_from_file_location("launch_isaac_udp_gamepad_camera", GAMEPAD_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to import {GAMEPAD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def frontier_metadata(result: Any | None, sim_config: Dict[str, Any]) -> Dict[str, Any]:
    frontier_cfg = sim_config.get("udp_gamepad_camera", {}).get("frontier", {})
    if result is None:
        return {
            "meters_per_pixel": float(frontier_cfg.get("meters_per_pixel", 0.1)),
            "frontiers": [],
            "agent_yaw": 0.0,
        }
    metadata = dict(getattr(result, "metadata", {}) or {})
    metadata["frontiers"] = list(getattr(result, "frontiers", []))
    return metadata


def merge_sim_config_for_omninav_slowfast(base: Dict[str, Any], slowfast: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(base)
    slow_sim = slowfast.get("sim", {})
    cfg["enable_lidar"] = True
    cfg.setdefault("camera", {})
    cfg["camera"].update(slow_sim.get("camera", {}))
    cfg["camera"]["single_view"] = False
    if "udp_gamepad_camera" in slow_sim:
        cfg["udp_gamepad_camera"] = slow_sim["udp_gamepad_camera"]
    return cfg


def controller_dt_from_sim_config(sim_config: Dict[str, Any]) -> float:
    controller_dt = sim_config.get("controller_dt")
    if controller_dt is not None and float(controller_dt) > 0.0:
        return float(controller_dt)
    controller_hz = max(float(sim_config.get("controller_hz", 10.0)), 1e-6)
    return 1.0 / controller_hz


def vln_execution_steps_from_sim_config(sim_config: Dict[str, Any]) -> int:
    dt = controller_dt_from_sim_config(sim_config)
    return max(1, int(round(1.0 / max(dt, 1e-6))))


class KimiVlnWorkflow:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.out_dir / "trace.jsonl"
        self.report_path = self.out_dir / "analysis_report.md"
        self.summary_path = self.out_dir / "summary.json"

        self.uninavid_task = load_yaml(Path(args.uninavid_task))
        self.socialnav_task = load_yaml(Path(args.socialnav_task))
        self.omninav_slowfast_task = load_yaml(Path(args.omninav_slowfast_task))
        self.prompt_config = load_yaml(Path(args.prompt_config))
        self.kimi_config = load_yaml(Path(args.kimi_config))
        self.skill_doc = Path(args.skill_doc).read_text(encoding="utf-8")

        if args.gpu is not None:
            self.uninavid_task.setdefault("sim", {})["gpu_id"] = int(args.gpu)
            self.omninav_slowfast_task.setdefault("sim", {})["gpu_id"] = int(args.gpu)
        self.uninavid_task.setdefault("skill", {})["server_url"] = args.uninavid_url.rstrip("/")
        self.socialnav_task.setdefault("skill", {})["server_url"] = args.socialnav_url.rstrip("/")
        self.omninav_slowfast_task.setdefault("skill", {})["server_url"] = args.omninav_slowfast_url.rstrip("/")

        if self.args.start_name != "unknown" or self.args.goal_name != "unknown":
            self._override_poses_from_refs()

        self.kimi_client = KimiVlnDecisionClient(self.kimi_config, self.prompt_config, self.skill_doc)
        if not self.kimi_client.is_available():
            raise RuntimeError("Kimi client is unavailable. Set KIMI_API_KEY and model config.")

        self.skills = {
            "uninavid": create_policy("uninavid", self.uninavid_task["skill"]),
            "socialnav": create_policy("socialnav", self.socialnav_task["skill"]),
            "omninav_slowfast": create_policy("omninav_slowfast", self.omninav_slowfast_task["skill"]),
        }
        self.controllers = {
            "uninavid": LocalController(self.uninavid_task.get("controller", {})),
            "socialnav": LocalController(self.socialnav_task.get("controller", {})),
            "omninav_slowfast": LocalController(self.omninav_slowfast_task.get("controller", {})),
        }
        self.task_by_skill = {
            "uninavid": self.uninavid_task,
            "socialnav": self.socialnav_task,
            "omninav_slowfast": self.omninav_slowfast_task,
        }

        self.sim = None
        self.frontier_helpers: Any | None = None
        self.frontier_runtime: Any | None = None
        self.lidar_config: Any | None = None
        self.frame_recorder = FrameRecorder(self.out_dir, save_images=True)
        self.first_frame = None
        self.vln_frames: dict[str, list[Any]] = {"uninavid": [], "socialnav": [], "omninav_slowfast": []}
        self.active_vln: Optional[str] = None
        self.last_decision: Dict[str, Any] = {}
        self.last_kimi_pose: Optional[Pose] = None
        self.sim_config: Dict[str, Any] = {}
        self.controller_dt_sec = 0.1
        self.vln_execution_steps = 10
        self.trajectory_points: list[TrajectoryPoint] = []
        self.social_zones: list[SocialZone] = self._load_social_zones()

    def setup(self) -> Any:
        check_service("UniNaVid", self.args.uninavid_url)
        check_service("SocialNav", self.args.socialnav_url)
        check_service("OmniNav slow-fast", self.args.omninav_slowfast_url)

        ok, err = memory_writer.create_memory_file(self.args.memory_type)
        if not ok:
            raise RuntimeError(err or "failed to create memory file")
        print(f"[memory] file: {memory_path(self.args.memory_type)}", flush=True)

        for skill in self.skills.values():
            skill.reset()

        sim_cfg = merge_sim_config_for_omninav_slowfast(
            self.uninavid_task.get("sim", {}),
            self.omninav_slowfast_task,
        )
        self.sim_config = sim_cfg
        self.controller_dt_sec = controller_dt_from_sim_config(sim_cfg)
        self.vln_execution_steps = vln_execution_steps_from_sim_config(sim_cfg)
        print(
            f"[vln] execution_steps_per_request={self.vln_execution_steps} "
            f"controller_dt={self.controller_dt_sec:.3f}s",
            flush=True,
        )
        self._setup_frontier(sim_cfg)
        self.sim = create_simulator(sim_cfg)
        episode_cfg = {
            "scene_id": self.uninavid_task.get("scene_id", "unknown"),
            "start_pose": self.uninavid_task.get("start_pose", {}),
            "goal_xyz": self.socialnav_task.get("goal_xyz", self.uninavid_task.get("goal_xyz")),
        }
        obs = self.sim.reset(episode_cfg)
        self.first_frame = obs.rgb_front.copy()
        self.frame_recorder.record(obs.rgb_front, obs.step, prefix="front")
        self._record_pose(obs, 0.0)
        write_jsonl(self.trace_path, "episode_start", {"episode_cfg": episode_cfg})
        return obs

    def _setup_frontier(self, sim_cfg: Dict[str, Any]) -> None:
        frontier_cfg = sim_cfg.get("udp_gamepad_camera", {}).get("frontier", {})
        if not bool(frontier_cfg.get("enabled", False)):
            return
        self.frontier_helpers = load_gamepad_helpers()
        self.frontier_runtime = self.frontier_helpers.create_frontier_runtime(frontier_cfg)
        self.lidar_config = load_lidar_config()
        if self.frontier_runtime is None:
            raise RuntimeError("omninav_slowfast frontier config is enabled but runtime was not created")

    def run(self) -> Dict[str, Any]:
        obs = self.setup()
        success = False
        failure_type = "none"
        stop_reason = ""
        step = 0
        force_decision = True
        force_decision_reason = "initial_decision"

        try:
            while step < int(self.args.max_steps):
                should_call_kimi, decision_reason, distance_since_kimi, decision_threshold = self._should_call_kimi(
                    obs,
                    force_decision=force_decision,
                    force_decision_reason=force_decision_reason,
                )
                if should_call_kimi:
                    print(
                        f"[kimi] trigger reason={decision_reason} "
                        f"distance_since_last={distance_since_kimi} threshold={decision_threshold}",
                        flush=True,
                    )
                    decision = self.call_kimi(
                        obs,
                        step,
                        decision_reason=decision_reason,
                        distance_since_kimi=distance_since_kimi,
                        decision_distance_threshold=decision_threshold,
                    )
                    self.last_kimi_pose = Pose(obs.pose.x, obs.pose.y, obs.pose.yaw)
                    self.last_decision = decision
                    write_decision_memory(decision, self.args.memory_type)
                    write_jsonl(
                        self.trace_path,
                        "kimi_decision",
                        {
                            "step": step,
                            "trigger_reason": decision_reason,
                            "distance_since_last_kimi_m": distance_since_kimi,
                            "decision_distance_threshold_m": decision_threshold,
                            "pose": obs.pose.to_dict(),
                            "decision": decision,
                        },
                    )

                    if bool(decision.get("task_success", False)):
                        success = True
                        stop_reason = str(decision.get("reason", "Kimi reported task success"))
                        break

                    tool = parse_vln_tool(decision)
                    print(f"[kimi] vln_tool={tool}", flush=True)
                    if tool["action"] == "stop":
                        stop_reason = tool["reason"] or str(decision.get("reason", "Kimi requested stop"))
                        failure_type = "kimi_stopped"
                        print(f"[vln] Kimi requested stop: {stop_reason}", flush=True)
                        break
                    if tool["name"] in self.skills:
                        if self.active_vln != tool["name"]:
                            print(
                                f"[vln] switch active_vln {self.active_vln} -> {tool['name']}: {tool['reason']}",
                                flush=True,
                            )
                        self.active_vln = tool["name"]
                    elif tool["name"] == "none":
                        if self.active_vln is not None:
                            print(
                                f"[vln] keep active_vln={self.active_vln}: "
                                f"{tool['reason'] or 'Kimi did not request a switch or stop'}",
                                flush=True,
                            )
                        else:
                            stop_reason = tool["reason"] or "Kimi returned no VLN tool before starting a VLN"
                            failure_type = "no_active_vln"
                            break
                    else:
                        self.active_vln = None
                        stop_reason = f"Unknown VLN tool: {tool['name']}"
                        failure_type = "bad_kimi_tool"
                        break
                    force_decision = False
                    force_decision_reason = ""

                if self.active_vln is None:
                    failure_type = "no_active_vln"
                    stop_reason = "No active VLN after Kimi decision"
                    break

                remaining_steps = int(self.args.max_steps) - step
                obs, response, command, vln_requested_stop, executed_steps = self.run_one_vln_step(
                    obs,
                    self.active_vln,
                    step,
                    remaining_steps=remaining_steps,
                )
                step += executed_steps

                if response.service_error:
                    failure_type = "service_error"
                    stop_reason = response.service_error
                    break
                if vln_requested_stop:
                    print(
                        f"[vln:{self.active_vln}] model requested stop; waiting for Kimi decision policy",
                        flush=True,
                    )
                    force_decision = True
                    force_decision_reason = "vln_requested_stop"

            else:
                failure_type = "timeout"
                stop_reason = f"Reached max_steps={self.args.max_steps}"

        finally:
            self.write_videos()
            final_pose = obs.pose.to_dict()
            final_pose["z"] = float(obs.metadata.get("z", self.uninavid_task.get("start_pose", {}).get("z", 0.0)))
            final_pose["yaw_deg"] = float(math.degrees(obs.pose.yaw))

            traj_path = self.out_dir / "trajectory.json"
            record_trajectory(
                self.trajectory_points,
                traj_path,
                episode_id=str(self.args.out_dir).split("/")[-1] if self.args.out_dir else "episode",
                start_name=self.args.start_name,
                goal_name=self.args.goal_name,
                goal_pose=self._goal_pose(),
                instruction=str(self.uninavid_task.get("instruction", "")),
            )
            print(f"[trajectory] wrote {traj_path}", flush=True)
            self.close()

        summary = {
            "success": success,
            "failure_type": failure_type,
            "stop_reason": stop_reason,
            "num_steps": step,
            "active_vln": self.active_vln,
            "last_decision": self.last_decision,
            "memory_path": str(memory_path(self.args.memory_type)),
            "kimi_decision_distance_m": float(self.args.kimi_decision_distance_m),
            "socialnav_kimi_decision_distance_m": self._kimi_distance_threshold_for_skill("socialnav"),
            "controller_dt_sec": self.controller_dt_sec,
            "vln_execution_steps_per_request": self.vln_execution_steps,
            "trace_path": str(self.trace_path),
            "report_path": str(self.report_path),
            "trajectory_path": str(traj_path),
            "final_pose": final_pose,
        }
        self.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        self.write_report(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary

    def _should_call_kimi(
        self,
        obs: Any,
        *,
        force_decision: bool,
        force_decision_reason: str,
    ) -> tuple[bool, str, Optional[float], Optional[float]]:
        if force_decision:
            return True, force_decision_reason or "forced", None, self._current_kimi_distance_threshold()
        if self.last_kimi_pose is None:
            return True, "no_previous_kimi_pose", None, self._current_kimi_distance_threshold()

        distance = obs.pose.distance_to((self.last_kimi_pose.x, self.last_kimi_pose.y))
        threshold = self._current_kimi_distance_threshold()
        if distance > threshold:
            return True, f"moved_more_than_{threshold:.2f}m", distance, threshold
        return False, "distance_below_threshold", distance, threshold

    def _current_kimi_distance_threshold(self) -> float:
        return self._kimi_distance_threshold_for_skill(self.active_vln)

    def _kimi_distance_threshold_for_skill(self, skill_name: Optional[str]) -> float:
        threshold = float(self.args.kimi_decision_distance_m)
        if skill_name == "socialnav":
            threshold *= SOCIALNAV_KIMI_DISTANCE_FACTOR
        return threshold

    def call_kimi(
        self,
        obs: Any,
        step: int,
        *,
        decision_reason: str,
        distance_since_kimi: Optional[float],
        decision_distance_threshold: Optional[float],
    ) -> Dict[str, Any]:
        assert self.first_frame is not None
        memory_text = read_memory(self.args.memory_type)
        pose = obs.pose
        is_indoor = self._is_indoor(obs)
        if is_indoor:
            print(f"[kimi] indoor location detected at step={step}; hiding exact pose/distances", flush=True)

        context = {
            "step": step,
            "decision_trigger_reason": decision_reason,
            "distance_since_last_kimi_m": distance_since_kimi,
            "decision_distance_threshold_m": decision_distance_threshold,
            "active_vln_running": self.active_vln is not None,
            "active_vln_name": self.active_vln or "none",
            "location": "indoor" if is_indoor else "outdoor",
            "pose": {
                "x": pose.x,
                "y": pose.y,
                "z": obs.metadata.get("z"),
                "yaw": pose.yaw,
                "yaw_deg": math.degrees(pose.yaw),
            } if not is_indoor else {
                "x": None,
                "y": None,
                "z": None,
                "yaw": None,
                "yaw_deg": None,
                "note": "exact pose hidden while in indoor area",
            },
            "distances": {
                "uninavid_exit_target_m": distance_xy(pose, resolve_target_xy(self.uninavid_task)),
                "socialnav_goal_m": distance_xy(pose, resolve_target_xy(self.socialnav_task)),
                "omninav_slowfast_exit_target_m": distance_xy(
                    pose,
                    resolve_target_xy(self.omninav_slowfast_task),
                ),
            } if not is_indoor else {
                "note": "distances hidden while in indoor area",
            },
            "task": {
                "uninavid_instruction": self.uninavid_task.get("instruction", ""),
                "socialnav_instruction": self.socialnav_task.get("instruction", ""),
                "omninav_slowfast_instruction": self.omninav_slowfast_task.get("instruction", ""),
                "socialnav_goal_xyz": self.socialnav_task.get("goal_xyz"),
                "socialnav_route_path": self.socialnav_task.get("amap_route_path"),
            },
            "memory": memory_text,
        }
        print(
            f"[kimi] call step={step} active={self.active_vln or 'none'} memory_chars={len(memory_text)}",
            flush=True,
        )
        decision = self.kimi_client.decide(context, self.first_frame, obs.rgb_front)
        print("[kimi] raw output begin", flush=True)
        print(decision.raw, flush=True)
        print("[kimi] raw output end", flush=True)
        return decision.parsed

    def run_one_vln_step(
        self,
        obs: Any,
        skill_name: str,
        step: int,
        *,
        remaining_steps: int,
    ) -> tuple[Any, Any, Any, bool, int]:
        task = self.task_by_skill[skill_name]
        pose = obs.pose
        target_xy = resolve_target_xy(task)
        request_obs = obs.copy()
        request_metadata: Dict[str, Any] = {
            "step": step,
            "active_vln": skill_name,
            "goal_xyz": task.get("goal_xyz"),
            "target_xy": target_xy,
        }
        if skill_name == "omninav_slowfast":
            frontier_block = self._build_omninav_slowfast_frontier_metadata(obs)
            request_obs.metadata["frontier"] = frontier_block
            request_metadata["frontier"] = frontier_block
            request_metadata["frontiers"] = frontier_block.get("frontiers", [])

        request = SkillRequest(
            instruction=str(task.get("instruction", "")),
            observation=request_obs,
            location_state=build_location_state(task, skill_name),
            target_xy=target_xy,
            target_building=str(task.get("target_building", "")),
            target_poi=str(task.get("target_poi", "")),
            memory_summary=read_memory(self.args.memory_type),
            metadata=request_metadata,
        )
        self.vln_frames[skill_name].append(obs.rgb_front.copy())
        print(
            f"[vln:{skill_name}] request step={step} pose=({pose.x:.3f},{pose.y:.3f},{pose.yaw:.3f}) "
            f"target_xy={target_xy}",
            flush=True,
        )
        response = self.skills[skill_name].act(request)
        original_stop = bool(response.stop)
        ignored_rule_distance_stop = self._is_rule_distance_stop(skill_name, response)
        if ignored_rule_distance_stop:
            response.metadata["vln_original_stop"] = True
            response.metadata["runner_ignored_rule_distance_stop"] = True
            response.stop = False
        vln_requested_stop = bool(response.stop)
        command = self.controllers[skill_name].update(response)
        print(
            f"[vln:{skill_name}] response stop={response.stop} original_stop={original_stop} "
            f"ignored_rule_distance_stop={ignored_rule_distance_stop} arrive={response.arrive_pred:.3f} "
            f"actions={response.action_commands} waypoints={len(response.waypoint_plan)} "
            f"reason={response.reason} error={response.service_error}",
            flush=True,
        )
        print(f"[vln:{skill_name}] command={command_to_dict(command)}", flush=True)
        steps_to_execute = min(max(remaining_steps, 0), self.vln_execution_steps)
        if response.service_error or vln_requested_stop:
            steps_to_execute = min(max(remaining_steps, 0), 1)
        next_obs = obs
        for exec_index in range(steps_to_execute):
            next_obs = self.sim.step(command)
            self.frame_recorder.record(next_obs.rgb_front, next_obs.step, prefix="front")
            self.vln_frames[skill_name].append(next_obs.rgb_front.copy())
            elapsed_time = float(step + exec_index + 1) * self.controller_dt_sec
            self._record_pose(next_obs, elapsed_time)
            print(
                f"[vln:{skill_name}] execute {exec_index + 1}/{steps_to_execute} "
                f"sim_step={next_obs.step} pose=({next_obs.pose.x:.3f},{next_obs.pose.y:.3f},{next_obs.pose.yaw:.3f})",
                flush=True,
            )
        write_jsonl(
            self.trace_path,
            "vln_step",
            {
                "step": step,
                "end_step": step + steps_to_execute,
                "skill": skill_name,
                "pose": pose.to_dict(),
                "end_pose": next_obs.pose.to_dict(),
                "target_xy": target_xy,
                "original_stop": original_stop,
                "vln_requested_stop": vln_requested_stop,
                "ignored_rule_distance_stop": ignored_rule_distance_stop,
                "execution_steps_requested": self.vln_execution_steps,
                "execution_steps_executed": steps_to_execute,
                "controller_dt_sec": self.controller_dt_sec,
                "response": response.to_dict(),
                "command": command_to_dict(command),
            },
        )
        return next_obs, response, command, vln_requested_stop, steps_to_execute

    def _is_rule_distance_stop(self, skill_name: str, response: Any) -> bool:
        if not bool(response.stop):
            return False
        if any(str(action).lower().strip() == "stop" for action in response.action_commands):
            return False
        if bool(response.metadata.get("final_goal_distance_stop", False)):
            return False
        if skill_name == "omninav_slowfast" and self._omninav_slowfast_final_decision(response):
            return False

        threshold = self._skill_stop_threshold(skill_name)
        return float(response.arrive_pred) > threshold

    def _skill_stop_threshold(self, skill_name: str) -> float:
        skill_cfg = self.task_by_skill.get(skill_name, {}).get("skill", {})
        default = 0.5
        if skill_name == "omninav_slowfast":
            default = 0.5
        return float(skill_cfg.get("stop_threshold", default))

    @staticmethod
    def _omninav_slowfast_final_decision(response: Any) -> bool:
        raw = response.raw_output if isinstance(response.raw_output, dict) else {}
        slow = raw.get("slow") if isinstance(raw.get("slow"), dict) else {}
        return bool(raw.get("is_final_decision", False) or slow.get("is_final_decision", False))

    def _override_poses_from_refs(self) -> None:
        """Override start/goal poses using chagee_task_point_traj.json."""
        refs_path = Path(self.args.refs)
        if not refs_path.exists():
            raise FileNotFoundError(f"Reference trajectory file not found: {refs_path}")
        refs = load_reference_tasks(refs_path)
        key = (self.args.start_name, self.args.goal_name)
        if key not in refs:
            raise KeyError(
                f"No reference task for start_name={self.args.start_name}, "
                f"goal_name={self.args.goal_name} in {refs_path}"
            )
        ref = refs[key]
        start_pose = ref.start_pose
        goal_pose = ref.goal_pose

        self.uninavid_task.setdefault("start_pose", {})
        self.uninavid_task["start_pose"]["x"] = start_pose[0]
        self.uninavid_task["start_pose"]["y"] = start_pose[1]
        self.uninavid_task["start_pose"]["z"] = start_pose[2]
        if "yaw" not in self.uninavid_task["start_pose"]:
            self.uninavid_task["start_pose"]["yaw"] = 0.0

        self.socialnav_task["goal_xyz"] = [goal_pose[0], goal_pose[1], goal_pose[2]]
        self.socialnav_task["target_xy"] = [goal_pose[0], goal_pose[1]]
        self.omninav_slowfast_task["goal_xyz"] = [goal_pose[0], goal_pose[1], goal_pose[2]]

        print(
            f"[refs] overridden poses from {refs_path.name}: "
            f"start={start_pose}, goal={goal_pose}",
            flush=True,
        )

    def _load_social_zones(self) -> list[SocialZone]:
        social_path = Path(self.args.social)
        if not social_path.exists():
            print(f"[social] warning: social zone file not found: {social_path}", flush=True)
            return []
        return load_social_zones(social_path)

    def _is_indoor(self, obs: Any) -> bool:
        """Return True if the agent is inside any zone marked as 'indoor'."""
        x, y = float(obs.pose.x), float(obs.pose.y)
        for zone in self.social_zones:
            if zone.location == "indoor" and point_in_polygon(x, y, zone.polygon):
                return True
        return False

    def _record_pose(self, obs: Any, timestamp: float) -> None:
        z = float(obs.metadata.get("z", self.uninavid_task.get("start_pose", {}).get("z", 0.0)))
        self.trajectory_points.append(
            TrajectoryPoint(
                x=float(obs.pose.x),
                y=float(obs.pose.y),
                z=z,
                timestamp=float(timestamp),
            )
        )

    def _goal_pose(self) -> tuple[float, float, float]:
        goal = self.socialnav_task.get("goal_xyz") or self.uninavid_task.get("goal_xyz")
        if goal is not None and len(goal) >= 3:
            return (float(goal[0]), float(goal[1]), float(goal[2]))
        start_z = self.uninavid_task.get("start_pose", {}).get("z", 0.0)
        target_xy = resolve_target_xy(self.socialnav_task) or resolve_target_xy(self.uninavid_task)
        if target_xy is not None:
            return (target_xy[0], target_xy[1], float(start_z))
        return (0.0, 0.0, float(start_z))

    def _build_omninav_slowfast_frontier_metadata(self, obs: Any) -> Dict[str, Any]:
        if self.frontier_runtime is None or self.frontier_helpers is None or self.lidar_config is None:
            raise RuntimeError("omninav_slowfast selected but frontier runtime is not available")
        scan = self.sim.get_lidar_data() if self.sim is not None else None
        if scan is None:
            raise RuntimeError("omninav_slowfast selected but LiDAR data is not available")
        result = self.frontier_helpers.update_frontier_from_scan(
            self.frontier_runtime,
            scan,
            frontier_pose_from_observation(obs),
            self.lidar_config,
        )
        return frontier_metadata(result, self.omninav_slowfast_task.get("sim", {}))

    def write_videos(self) -> None:
        for name, frames in self.vln_frames.items():
            out = self.out_dir / name
            path = VideoRecorder(out, fps=10).write_video(frames, "front_video.mp4")
            print(f"[video] {name}: {path}", flush=True)

    def write_report(self, summary: Dict[str, Any]) -> None:
        lines = [
            "# Kimi VLN Workflow Report",
            "",
            f"- Success: {summary['success']}",
            f"- Failure Type: {summary['failure_type']}",
            f"- Stop Reason: {summary['stop_reason']}",
            f"- Steps: {summary['num_steps']}",
            f"- Active VLN: {summary['active_vln']}",
            f"- Kimi Decision Distance: {summary['kimi_decision_distance_m']}m",
            f"- SocialNav Kimi Decision Distance: {summary['socialnav_kimi_decision_distance_m']}m",
            f"- Controller dt: {summary['controller_dt_sec']}s",
            f"- VLN Execution Steps Per Request: {summary['vln_execution_steps_per_request']}",
            f"- Memory: {summary['memory_path']}",
            f"- Trace: {summary['trace_path']}",
        ]
        self.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def close(self) -> None:
        for skill in self.skills.values():
            skill.close()
        if self.frontier_runtime is not None:
            self.frontier_runtime.mapper.close()
        if self.sim is not None:
            self.sim.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Kimi-controlled UniNaVid/SocialNav workflow")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "out/runs/kimi_vln_workflow/latest"))
    parser.add_argument("--max-steps", type=int, default=11000)
    parser.add_argument("--kimi-decision-distance-m", type=float, default=3.0)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--memory-type", default="kimi_vln_workflow")
    parser.add_argument("--kimi-config", default=str(PROJECT_ROOT / "configs/agent/kimi.yaml"))
    parser.add_argument("--prompt-config", default=str(PROJECT_ROOT / "configs/prompts/kimi_vln_workflow.yaml"))
    parser.add_argument("--skill-doc", default=str(PROJECT_ROOT / "scripts/run/workflows/python/skill.md"))
    parser.add_argument(
        "--uninavid-task",
        default=str(PROJECT_ROOT / "configs/tasks/single_policy/skill_uninavid_exitnav.yaml"),
    )
    parser.add_argument(
        "--socialnav-task",
        default=str(PROJECT_ROOT / "configs/tasks/single_policy/skill_socialnav_route_following.yaml"),
    )
    parser.add_argument(
        "--omninav-slowfast-task",
        default=str(PROJECT_ROOT / "configs/tasks/single_policy/skill_omninav_slowfast_indoor_exit.yaml"),
    )
    parser.add_argument("--uninavid-url", default="http://127.0.0.1:8020")
    parser.add_argument("--socialnav-url", default="http://127.0.0.1:8000")
    parser.add_argument("--omninav-slowfast-url", default="http://127.0.0.1:8021")
    parser.add_argument("--start-name", default="unknown")
    parser.add_argument("--goal-name", default="unknown")
    parser.add_argument(
        "--refs",
        default=str(PROJECT_ROOT / "dataset" / "chagee" / "chagee_task_point_traj.json"),
        help="Reference trajectory JSON used to resolve --start-name / --goal-name poses.",
    )
    parser.add_argument(
        "--social",
        default=str(PROJECT_ROOT / "dataset" / "chagee" / "chagee_social.json"),
        help="Social zone JSON used to detect indoor/outdoor location.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = KimiVlnWorkflow(args).run()
        return 0 if summary.get("success") else 1
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
