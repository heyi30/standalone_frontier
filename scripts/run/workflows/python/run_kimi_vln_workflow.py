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

import numpy as np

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
    TrajectoryPoint,
    load_reference_tasks,
    record_trajectory,
)
from i2o2i_nav.recording.frame_recorder import FrameRecorder  # noqa: E402
from i2o2i_nav.recording.video_recorder import VideoRecorder  # noqa: E402
from i2o2i_nav.sim.isaac.lidar import load_lidar_config  # noqa: E402
from i2o2i_nav.sim.factory import create_simulator  # noqa: E402
from i2o2i_nav.tools.debug import (  # noqa: E402
    CameraParams,
    GridMapParams,
    TrajectoryVideoOverlay,
)
from i2o2i_nav.tools.generate_amap_like_route import (  # noqa: E402
    generate_or_load_socialnav_route,
)
from i2o2i_nav.tools.location_state import SocialZoneLocationStateEstimator  # noqa: E402
from i2o2i_nav.policy import memory_writer  # noqa: E402
from i2o2i_nav.policy.registry import create_policy  # noqa: E402
from kimi_vln_client import KimiVlnDecisionClient  # noqa: E402

GAMEPAD_SCRIPT = PROJECT_ROOT / "scripts" / "tools" / "launch_isaac_udp_gamepad_camera.py"
SOCIALNAV_KIMI_DISTANCE_FACTOR = 3.0


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(value: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not absolute."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_isaac_3dgs_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load the canonical Isaac Sim scene config."""
    if path is None:
        path = PROJECT_ROOT / "configs" / "sim" / "isaac_3dgs.yaml"
    return load_yaml(resolve_path(path))


def scene_id_from_usd_path(usd_path: str | Path) -> str:
    """Derive a short scene id from the USD filename.

    Strips common suffixes like ``_cut0_with_collision`` and extensions so
    ``chagee_cut0_with_collision.usdc`` becomes ``chagee``.
    """
    name = Path(usd_path).stem
    for suffix in ("_cut0_with_collision", "_with_collision", "_cut0"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name or "scene"


def resolve_start_goal_from_refs(
    start_name: str,
    goal_name: str,
    refs_path: Path,
    refs: Optional[Dict[Tuple[str, str], Any]] = None,
) -> tuple[Dict[str, float], list[float]]:
    """Resolve named start/goal to a start pose and goal xyz.

    Returns ``(start_pose_dict, goal_xyz_list)`` using the reference task
    trajectory JSON. The start pose uses the reference ``start_pose`` and
    ``goal_pose`` directly. If only the reverse direction exists, the two
    poses are swapped so the route still goes from ``start_name`` to
    ``goal_name``.
    """
    if refs is None:
        refs = load_reference_tasks(refs_path)
    key = (start_name, goal_name)
    reverse_key = (goal_name, start_name)

    if key in refs:
        ref = refs[key]
        swapped = False
    elif reverse_key in refs:
        ref = refs[reverse_key]
        swapped = True
    else:
        raise KeyError(
            f"No reference task for ({start_name}, {goal_name}) or reversed in {refs_path}"
        )

    if swapped:
        start_xyz = ref.goal_pose
        goal_xyz_tuple = ref.start_pose
        print(
            f"[refs] resolved reversed task ({goal_name}, {start_name}) -> ({start_name}, {goal_name})",
            flush=True,
        )
    else:
        start_xyz = ref.start_pose
        goal_xyz_tuple = ref.goal_pose

    start_pose = {
        "x": float(start_xyz[0]),
        "y": float(start_xyz[1]),
        "z": float(start_xyz[2]),
        "yaw": 0.0,
    }
    goal_xyz = [float(goal_xyz_tuple[0]), float(goal_xyz_tuple[1]), float(goal_xyz_tuple[2])]
    return start_pose, goal_xyz


def write_jsonl(path: Path, event_type: str, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"time": time.time(), "event_type": event_type, "data": data}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def check_service(name: str, server_url: str, timeout: float = 5.0) -> None:
    url = f"{server_url.rstrip('/')}/health"
    try:
        resp = requests.get(url, timeout=timeout)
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


def merge_sim_config_for_omninav_slowfast(
    base: Dict[str, Any],
    slowfast: Dict[str, Any],
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(base)
    slow_sim = slowfast.get("sim", {})
    overrides = overrides or {}
    if overrides.get("enable_lidar") is not None:
        cfg["enable_lidar"] = bool(overrides["enable_lidar"])
    cfg.setdefault("camera", {})
    cfg["camera"].update(slow_sim.get("camera", {}))
    camera_overrides = overrides.get("camera", {})
    if camera_overrides.get("single_view") is not None:
        cfg["camera"]["single_view"] = bool(camera_overrides["single_view"])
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
        self.workflow_config = load_yaml(resolve_path(args.config))
        self.isaac_3dgs_config = load_isaac_3dgs_config(
            self.workflow_config.get("isaac_3dgs_config")
        )

        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.out_dir / "trace.jsonl"
        self.report_path = self.out_dir / "analysis_report.md"
        self.summary_path = self.out_dir / "summary.json"

        self.memory_type = self.workflow_config.get("memory_type", "kimi_vln_workflow")
        self.max_steps = int(self.workflow_config.get("max_steps", 11000))
        self.kimi_decision_distance_m = float(
            self.workflow_config.get("kimi_decision_distance_m", 3.0)
        )
        self.socialnav_kimi_distance_factor = float(
            self.workflow_config.get("socialnav_kimi_distance_factor", SOCIALNAV_KIMI_DISTANCE_FACTOR)
        )
        self.max_vln_steps_without_kimi = int(
            self.workflow_config.get("max_vln_steps_without_kimi", 50)
        )

        self.service_health_timeout = float(
            self.workflow_config.get("service_health", {}).get("timeout_seconds", 5.0)
        )
        overlay_cfg = self.workflow_config.get("overlay", {})
        self.overlay_enabled = bool(overlay_cfg.get("enabled", True))
        # Overlay needs saved frames.
        self.frame_recorder_save_images = bool(
            self.workflow_config.get("frame_recorder", {}).get("save_images", True)
        ) or self.overlay_enabled
        self.video_recorder_fps = int(
            self.workflow_config.get("video_recorder", {}).get("fps", 10)
        )
        self.omninav_slowfast_merge_config = dict(
            self.workflow_config.get("omninav_slowfast", {}).get("merge_config", {})
        )

        memory_writer.set_unified_memory_type(self.memory_type)

        # Resolve named start/goal to coordinates.
        start_name = args.start_name or self.workflow_config.get("start_name", "unknown")
        goal_name = args.goal_name or self.workflow_config.get("goal_name", "unknown")
        refs_path = resolve_path(
            self.isaac_3dgs_config.get(
                "task_point_traj_json_path",
                PROJECT_ROOT / "dataset" / "chagee" / "chagee_task_point_traj.json",
            )
        )
        self.refs = load_reference_tasks(refs_path)
        start_pose, goal_xyz = resolve_start_goal_from_refs(
            start_name, goal_name, refs_path, refs=self.refs
        )
        self.start_name = start_name
        self.goal_name = goal_name
        self.start_pose = start_pose
        self.goal_xyz = goal_xyz

        # Initialize trajectory overlay renderer with the reference route.
        ref_key = (start_name, goal_name)
        if ref_key not in self.refs:
            ref_key = (goal_name, start_name)
        ref_task = self.refs.get(ref_key)
        overlay_cfg = self.workflow_config.get("overlay", {})
        camera_cfg = self.isaac_3dgs_config.get("camera", {})
        frontier_cfg = self.isaac_3dgs_config.get("udp_gamepad_camera", {}).get("frontier", {})
        # Camera optical center height: positive overlay.camera_height_m overrides
        # obs.metadata["z"]; zero/negative uses the pose z (ghost camera mode).
        # Default to camera_cfg.height_m so the overlay matches the configured
        # camera height even if obs.metadata["z"] is not yet stabilized.
        camera_height_m = float(overlay_cfg.get("camera_height_m", camera_cfg.get("height_m", 0.0)))
        self.overlay = TrajectoryVideoOverlay(
            camera=CameraParams(
                width=int(camera_cfg.get("width", 640)),
                height=int(camera_cfg.get("height", 480)),
                hfov_deg=float(camera_cfg.get("hfov_deg", 90.0)),
                pitch_deg=float(camera_cfg.get("pitch_deg", 0.0)),
                height_m=camera_height_m,
            ),
            grid_map_params=GridMapParams(
                width=int(frontier_cfg.get("width", 400)),
                height=int(frontier_cfg.get("height", 400)),
                meters_per_pixel=float(frontier_cfg.get("meters_per_pixel", 0.1)),
                origin_x=float(frontier_cfg.get("origin_x", 0.0)),
                origin_y=float(frontier_cfg.get("origin_y", 0.0)),
            ),
            grid_panel_size=int(overlay_cfg.get("grid_panel_size", 400)),
            fp_enabled=bool(overlay_cfg.get("first_person", True)),
            grid_enabled=bool(overlay_cfg.get("grid_map", True)),
            grid_egocentric=bool(overlay_cfg.get("grid_egocentric", True)),
        )
        if self.overlay_enabled and ref_task is not None:
            self.overlay.set_global_route(
                [(p.x, p.y, p.z) for p in ref_task.trajectory]
            )

        # Derive scene id from the USD path and generate/cache the SocialNav route.
        self.scene_id = scene_id_from_usd_path(
            self.isaac_3dgs_config.get("usd_path", "scene")
        )
        route_cache_dir = resolve_path(
            self.workflow_config.get("socialnav_route_cache_dir", "out/routes")
        )
        self.socialnav_route_path = self._ensure_socialnav_route(
            refs_path=refs_path,
            route_cache_dir=route_cache_dir,
        )

        # Load skill task YAMLs and override their sim/start/goal config with the
        # canonical isaac_3dgs.yaml and resolved poses.
        task_paths = self.workflow_config.get("tasks", {})
        self.uninavid_task = self._load_task(task_paths, "uninavid", start_pose, goal_xyz)
        self.socialnav_task = self._load_task(task_paths, "socialnav", start_pose, goal_xyz)
        self.omninav_slowfast_task = self._load_task(task_paths, "omninav_slowfast", start_pose, goal_xyz)

        # Load Kimi agent/prompt/skill-doc.
        self.prompt_config = load_yaml(resolve_path(self.workflow_config.get("prompt_config")))
        self.kimi_config = load_yaml(resolve_path(self.workflow_config.get("kimi_config")))
        self.skill_doc = resolve_path(self.workflow_config.get("skill_doc")).read_text(encoding="utf-8")

        if args.gpu is not None:
            self.uninavid_task.setdefault("sim", {})["gpu_id"] = int(args.gpu)
            self.omninav_slowfast_task.setdefault("sim", {})["gpu_id"] = int(args.gpu)

        services = self.workflow_config.get("services", {})
        self.uninavid_task.setdefault("skill", {})["server_url"] = (
            args.uninavid_url or services.get("uninavid_url", "http://127.0.0.1:8020")
        ).rstrip("/")
        self.socialnav_task.setdefault("skill", {})["server_url"] = (
            args.socialnav_url or services.get("socialnav_url", "http://127.0.0.1:8000")
        ).rstrip("/")
        self.omninav_slowfast_task.setdefault("skill", {})["server_url"] = (
            args.omninav_slowfast_url or services.get("omninav_slowfast_url", "http://127.0.0.1:8021")
        ).rstrip("/")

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
        self._latest_grid_map: Optional[np.ndarray] = None
        self.frame_recorder = FrameRecorder(self.out_dir, save_images=self.frame_recorder_save_images)
        self.first_frame = None
        self.vln_frames: dict[str, list[Any]] = {"uninavid": [], "socialnav": [], "omninav_slowfast": []}
        self.active_vln: Optional[str] = None
        self.last_decision: Dict[str, Any] = {}
        self.last_kimi_pose: Optional[Pose] = None
        self.vln_steps_since_kimi: int = 0
        self.sim_config: Dict[str, Any] = {}
        self.controller_dt_sec = 0.1
        self.vln_execution_steps = 10
        self.trajectory_points: list[TrajectoryPoint] = []
        self.zone_estimator = SocialZoneLocationStateEstimator(
            {
                "social_json_path": resolve_path(
                    self.isaac_3dgs_config.get(
                        "social_json_path",
                        PROJECT_ROOT / "dataset" / "chagee" / "chagee_social.json",
                    )
                )
            }
        )

    def _ensure_socialnav_route(
        self,
        refs_path: Path,
        route_cache_dir: Path,
    ) -> Path:
        """Generate or reuse the AMap-like route for SocialNav from the reference trajectory."""
        explicit_route = self.workflow_config.get("socialnav_route_path")
        if explicit_route:
            path = resolve_path(explicit_route)
            print(f"[route] using explicit socialnav_route_path: {path}", flush=True)
            return path

        route_path = generate_or_load_socialnav_route(
            refs_path=refs_path,
            start_name=self.start_name,
            goal_name=self.goal_name,
            scene_id=self.scene_id,
            output_dir=route_cache_dir / self.scene_id,
        )
        return route_path

    def _load_task(
        self,
        task_paths: Dict[str, Any],
        skill_name: str,
        start_pose: Dict[str, float],
        goal_xyz: list[float],
    ) -> Dict[str, Any]:
        """Load a single-policy task YAML and overlay sim/start/goal config."""
        default_path = PROJECT_ROOT / "configs" / "tasks" / "single_policy"
        path_map = {
            "uninavid": default_path / "skill_uninavid_exitnav.yaml",
            "socialnav": default_path / "skill_socialnav_route_following.yaml",
            "omninav_slowfast": default_path / "skill_omninav_slowfast_indoor_exit.yaml",
        }
        path = resolve_path(task_paths.get(skill_name, path_map[skill_name]))
        task = load_yaml(path)

        # Canonical sim config always comes from isaac_3dgs.yaml.
        task["sim"] = dict(self.isaac_3dgs_config)

        # Override start/goal with named references.
        task["start_pose"] = start_pose
        task["goal_xyz"] = goal_xyz
        task["target_xy"] = [goal_xyz[0], goal_xyz[1]]
        if "success_distance_m" in task:
            task["goal_threshold"] = task["success_distance_m"]

        # Resolve SocialNav route file from the generated/cached route.
        if skill_name == "socialnav":
            task["amap_route_path"] = str(self.socialnav_route_path)
            task.setdefault("skill", {})["amap_route_path"] = str(self.socialnav_route_path)
            print(
                f"[task] socialnav route: {task['amap_route_path']}",
                flush=True,
            )

        return task

    def setup(self) -> Any:
        check_service("UniNaVid", self.uninavid_task["skill"]["server_url"], self.service_health_timeout)
        check_service("SocialNav", self.socialnav_task["skill"]["server_url"], self.service_health_timeout)
        check_service("OmniNav slow-fast", self.omninav_slowfast_task["skill"]["server_url"], self.service_health_timeout)

        ok, err = memory_writer.create_memory_file(self.memory_type)
        if not ok:
            raise RuntimeError(err or "failed to create memory file")
        print(f"[memory] file: {memory_path(self.memory_type)}", flush=True)

        for skill in self.skills.values():
            skill.reset()

        sim_cfg = merge_sim_config_for_omninav_slowfast(
            self.uninavid_task.get("sim", {}),
            self.omninav_slowfast_task,
            self.omninav_slowfast_merge_config,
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
        if self.overlay_enabled:
            self.overlay.add_step(
                obs.step,
                obs.pose,
                [],
                active_skill=self.active_vln,
                z=obs.metadata.get("z"),
            )
        write_jsonl(self.trace_path, "episode_start", {"episode_cfg": episode_cfg})
        return obs

    def _setup_frontier(self, sim_cfg: Dict[str, Any]) -> None:
        frontier_cfg = sim_cfg.get("udp_gamepad_camera", {}).get("frontier", {})
        if not bool(frontier_cfg.get("enabled", False)):
            return
        self.frontier_helpers = load_gamepad_helpers()
        self.frontier_runtime = self.frontier_helpers.create_frontier_runtime(frontier_cfg)
        self.lidar_config = load_lidar_config(
            config_path=resolve_path(
                self.workflow_config.get("lidar_config", "configs/sim/lidar.yaml")
            )
        )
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
            while step < self.max_steps:
                should_call_kimi, decision_reason, distance_since_kimi, decision_threshold = self._should_call_kimi(
                    obs,
                    force_decision=force_decision,
                    force_decision_reason=force_decision_reason,
                    vln_steps_without_kimi=self.vln_steps_since_kimi,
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
                    self.vln_steps_since_kimi = 0
                    self.last_decision = decision
                    write_decision_memory(decision, self.memory_type)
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

                remaining_steps = self.max_steps - step
                obs, response, command, vln_requested_stop, executed_steps = self.run_one_vln_step(
                    obs,
                    self.active_vln,
                    step,
                    remaining_steps=remaining_steps,
                )
                self.vln_steps_since_kimi += 1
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
                stop_reason = f"Reached max_steps={self.max_steps}"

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
                start_name=self.start_name,
                goal_name=self.goal_name,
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
            "memory_path": str(memory_path(self.memory_type)),
            "kimi_decision_distance_m": self.kimi_decision_distance_m,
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
        vln_steps_without_kimi: int,
    ) -> tuple[bool, str, Optional[float], Optional[float]]:
        threshold = self._current_kimi_distance_threshold()
        if force_decision:
            return True, force_decision_reason or "forced", None, threshold
        if self.last_kimi_pose is None:
            return True, "no_previous_kimi_pose", None, threshold

        distance = obs.pose.distance_to((self.last_kimi_pose.x, self.last_kimi_pose.y))
        if vln_steps_without_kimi >= self.max_vln_steps_without_kimi:
            return (
                True,
                f"stuck_vln_{vln_steps_without_kimi}_steps_without_kimi",
                distance,
                threshold,
            )
        if distance > threshold:
            return True, f"moved_more_than_{threshold:.2f}m", distance, threshold
        return False, "distance_below_threshold", distance, threshold

    def _current_kimi_distance_threshold(self) -> float:
        return self._kimi_distance_threshold_for_skill(self.active_vln)

    def _kimi_distance_threshold_for_skill(self, skill_name: Optional[str]) -> float:
        threshold = self.kimi_decision_distance_m
        if skill_name == "socialnav":
            threshold *= self.socialnav_kimi_distance_factor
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
        memory_text = read_memory(self.memory_type)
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
        is_indoor = self._is_indoor(obs)
        request_metadata: Dict[str, Any] = {
            "step": step,
            "active_vln": skill_name,
            "goal_xyz": task.get("goal_xyz"),
            "target_xy": target_xy,
            "indoor": is_indoor,
        }
        if is_indoor:
            request_metadata["pose_redacted"] = True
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
            memory_summary=read_memory(self.memory_type),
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
            if self.overlay_enabled:
                self.overlay.add_step(
                    next_obs.step,
                    next_obs.pose,
                    response.waypoint_plan,
                    active_skill=skill_name,
                    z=next_obs.metadata.get("z"),
                    grid_map=self._latest_grid_map,
                )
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

    def _is_indoor(self, obs: Any) -> bool:
        """Return True if the agent is inside any zone marked as 'indoor'."""
        return self.zone_estimator.is_indoor(float(obs.pose.x), float(obs.pose.y))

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
        if result is not None and hasattr(result, "grid_map"):
            self._latest_grid_map = np.asarray(result.grid_map, dtype=np.uint8)
        return frontier_metadata(result, self.omninav_slowfast_task.get("sim", {}))

    def write_videos(self) -> None:
        for name, frames in self.vln_frames.items():
            out = self.out_dir / name
            path = VideoRecorder(out, fps=self.video_recorder_fps).write_video(frames, "front_video.mp4")
            print(f"[video] {name}: {path}", flush=True)

        if self.overlay_enabled:
            overlay_path = self.out_dir / "episode_overlay.mp4"
            self.overlay.render_video(
                self.frame_recorder.out_dir,
                overlay_path,
                fps=self.video_recorder_fps,
            )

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
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "tasks" / "workflows" / "i2i2i_full.yaml"),
        help="Path to the Kimi VLN workflow YAML (configs/tasks/workflows/i2i2i_full.yaml).",
    )
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "out/runs/kimi_vln_workflow/latest"))
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--start-name", default=None, help="Override start_name from workflow config.")
    parser.add_argument("--goal-name", default=None, help="Override goal_name from workflow config.")
    parser.add_argument("--uninavid-url", default=None, help="Override UniNaVid service URL.")
    parser.add_argument("--socialnav-url", default=None, help="Override SocialNav service URL.")
    parser.add_argument("--omninav-slowfast-url", default=None, help="Override OmniNav slow-fast service URL.")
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
