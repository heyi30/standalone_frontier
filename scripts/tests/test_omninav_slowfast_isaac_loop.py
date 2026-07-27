#!/usr/bin/env python3
"""Manual IsaacSim loop smoke test for the OmniNav slow-fast skill.

This script is intentionally not a pytest test: it requires Isaac Sim, the
standalone frontier shared library, and a running OmniNav slow-fast HTTP
server.  It uses the encapsulated :class:`i2o2i_nav.sim.isaac_env.IsaacSimSimulator`
to drive the simulator and reuses the frontier runtime helpers from
``scripts/tools/launch_isaac_udp_gamepad_camera.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
GAMEPAD_SCRIPT = REPO_ROOT / "scripts" / "tools" / "launch_isaac_udp_gamepad_camera.py"
DEFAULT_SIM_CONFIG = REPO_ROOT / "configs" / "sim" / "isaac_3dgs.yaml"
DEFAULT_SKILL_CONFIG = REPO_ROOT / "configs" / "skills" / "omninav_slowfast.yaml"
DEFAULT_CAMERA_CONFIG = REPO_ROOT / "configs" / "sim" / "camera.yaml"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2o2i_nav.common.types import Observation, Pose, PolicyRequest
from i2o2i_nav.control.local_controller import LocalController
from i2o2i_nav.sim.isaac.lidar import load_lidar_config
from i2o2i_nav.sim.isaac_env import IsaacSimSimulator
from i2o2i_nav.policy.adapters.omninav_slowfast import OmniNavSlowFastPolicy


TARGET_REACHED_RADIUS_M = 0.2
TARGET_TIMEOUT_SEC = 5.0
MIN_TARGET_DRIVE_STEPS = 2


@dataclass
class FrontierPose:
    x: float
    y: float
    z: float
    yaw: float  # degrees, matching the helper script CameraPose convention


def load_yaml(path: Path) -> dict[str, Any]:
    with path.expanduser().open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_gamepad_helpers():
    spec = importlib.util.spec_from_file_location("launch_isaac_udp_gamepad_camera", GAMEPAD_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to import {GAMEPAD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def frontier_pose_from_observation(obs: Observation) -> FrontierPose:
    return FrontierPose(
        x=float(obs.pose.x),
        y=float(obs.pose.y),
        z=float(obs.metadata.get("z", 0.0)),
        yaw=math.degrees(float(obs.pose.yaw)),
    )


def frontier_metadata(result: Any | None, sim_config: dict[str, Any]) -> dict[str, Any]:
    frontier_cfg = sim_config.get("udp_gamepad_camera", {}).get("frontier", {})
    if result is None:
        return {
            "meters_per_pixel": float(frontier_cfg.get("meters_per_pixel", 0.1)),
            "frontiers": [],
        }
    metadata = dict(getattr(result, "metadata", {}) or {})
    metadata["frontiers"] = list(getattr(result, "frontiers", []))
    return metadata


def build_request(
    *,
    obs: Observation,
    frontier_result: Any | None,
    sim_config: dict[str, Any],
    instruction: str,
) -> PolicyRequest:
    request_obs = obs.copy()
    request_obs.metadata["frontier"] = frontier_metadata(frontier_result, sim_config)
    return PolicyRequest(
        instruction=instruction,
        observation=request_obs,
        metadata={"frontiers": request_obs.metadata["frontier"].get("frontiers", [])},
    )


def serializable_pose(pose: Pose | None) -> dict[str, float] | None:
    return pose.to_dict() if pose is not None else None


def _draw_square(image: Any, row: int, col: int, radius: int, color: list[int]) -> None:
    height, width = image.shape[:2]
    if 0 <= row < height and 0 <= col < width:
        image[max(0, row - radius) : min(height, row + radius + 1), max(0, col - radius) : min(width, col + radius + 1)] = color


def _draw_line(image: Any, start_rc: tuple[int, int], end_rc: tuple[int, int], color: list[int]) -> None:
    import numpy as np

    row0, col0 = start_rc
    row1, col1 = end_rc
    steps = max(abs(row1 - row0), abs(col1 - col0), 1)
    rows = np.rint(np.linspace(row0, row1, steps + 1)).astype(np.int64)
    cols = np.rint(np.linspace(col0, col1, steps + 1)).astype(np.int64)
    height, width = image.shape[:2]
    keep = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    image[rows[keep], cols[keep]] = color


def _local_xz_to_map_rc(local_xz: Any, agent_pixel: Any, agent_yaw: float, meters_per_pixel: float) -> tuple[int, int]:
    import numpy as np

    right, forward = np.asarray(local_xz, dtype=np.float64).reshape(-1)[:2]
    agent_row, agent_col = np.asarray(agent_pixel, dtype=np.float64).reshape(-1)[:2]
    yaw = float(agent_yaw)
    dcol_m = math.cos(yaw) * right + math.sin(yaw) * forward
    drow_m = math.sin(yaw) * right - math.cos(yaw) * forward
    return int(round(agent_row + drow_m / meters_per_pixel)), int(round(agent_col + dcol_m / meters_per_pixel))


def normalize_angle(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad <= -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def odom_yaw_to_map_yaw(odom_yaw_rad: float) -> float:
    return normalize_angle((math.pi * 0.5) - float(odom_yaw_rad))


def save_occmap_overlay_png(
    *,
    frontier_result: Any,
    response: Any,
    odom_yaw: float,
    output_path: Path,
    helpers: Any,
    scale: int = 1,
) -> None:
    import numpy as np

    grid = np.asarray(frontier_result.grid_map, dtype=np.uint8)
    palette = np.array(
        [
            [45, 45, 45],
            [235, 235, 235],
            [20, 20, 20],
        ],
        dtype=np.uint8,
    )
    image = palette[np.clip(grid, 0, 2)]
    height, width = grid.shape

    metadata = dict(getattr(frontier_result, "metadata", {}) or {})
    agent_pixel = metadata.get("agent_pixel")
    agent_yaw = odom_yaw_to_map_yaw(odom_yaw)
    meters_per_pixel = float(metadata.get("meters_per_pixel", getattr(frontier_result, "meters_per_pixel", 0.1)))

    if agent_pixel is not None:
        agent_row, agent_col = np.asarray(agent_pixel, dtype=np.float64).reshape(-1)[:2]
        _draw_square(image, int(round(agent_row)), int(round(agent_col)), 3, [0, 160, 255])

    for frontier in getattr(frontier_result, "frontiers", []):
        midpoint = frontier.get("midpoint_rc")
        if not midpoint or len(midpoint) != 2:
            continue
        row = int(round(float(midpoint[0])))
        col = int(round(float(midpoint[1])))
        _draw_square(image, row, col, 2, [255, 0, 0])

    selected_index = response.metadata.get("selected_frontier_index")
    frontiers = list(getattr(frontier_result, "frontiers", []))
    if selected_index is not None and 0 <= int(selected_index) < len(frontiers):
        midpoint = frontiers[int(selected_index)].get("midpoint_rc")
        if midpoint and len(midpoint) == 2:
            row = int(round(float(midpoint[0])))
            col = int(round(float(midpoint[1])))
            _draw_square(image, row, col, 5, [255, 220, 0])

    fast_waypoints = (response.raw_output or {}).get("fast", {}).get("waypoints_ego_meters", [])
    waypoint_pixels: list[tuple[int, int]] = []
    if agent_pixel is not None:
        for waypoint in fast_waypoints:
            row, col = _local_xz_to_map_rc(waypoint, agent_pixel, agent_yaw, meters_per_pixel)
            if 0 <= row < height and 0 <= col < width:
                waypoint_pixels.append((row, col))

    if waypoint_pixels:
        start = tuple(int(round(v)) for v in np.asarray(agent_pixel, dtype=np.float64).reshape(-1)[:2])
        for waypoint in waypoint_pixels:
            _draw_line(image, start, waypoint, [40, 120, 255])
            start = waypoint
        for waypoint in waypoint_pixels:
            _draw_square(image, waypoint[0], waypoint[1], 3, [0, 255, 255])

    if scale > 1:
        image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)

    helpers._write_rgb_png(image, output_path)


def run(args: argparse.Namespace) -> int:
    helpers = load_gamepad_helpers()
    sim_config = load_yaml(Path(args.sim_config))
    skill_config = load_yaml(Path(args.skill_config))
    camera_config = load_yaml(Path(args.camera_config))
    viewer_config = sim_config.get("udp_gamepad_camera", {})

    if args.server_url:
        skill_config["server_url"] = args.server_url
    if args.headless is not None:
        sim_config["headless"] = bool(args.headless)

    # The encapsulated simulator needs explicit lidar/collision flags and reads
    # the height-probe section from udp_gamepad_camera.
    sim_config["enable_lidar"] = True
    sim_config.setdefault("camera", {})["collision"] = camera_config.get("udp_gamepad_camera", {}).get(
        "collision",
        {"enabled": True, "radius_m": 0.025, "skin_m": 0.005},
    )

    print(f"[slowfast] repo root: {REPO_ROOT}")
    print(f"[slowfast] usd_path: {sim_config.get('usd_path')}")
    print(f"[slowfast] headless: {sim_config.get('headless')}")
    print(f"[slowfast] enable_lidar/collision/height_probe: {sim_config.get('enable_lidar')} / {sim_config.get('camera', {}).get('collision')} / {viewer_config.get('height_probe')}")

    frontier = helpers.create_frontier_runtime(viewer_config.get("frontier", {}))
    if frontier is None:
        raise SystemExit("frontier must be enabled in sim config for this smoke test")
    print("[slowfast] frontier runtime created")

    lidar_config = load_lidar_config()
    print(f"[slowfast] lidar enabled from config: {lidar_config.enabled}")

    print("[slowfast] creating IsaacSimSimulator...")
    sim = IsaacSimSimulator(sim_config)
    print("[slowfast] simulator created")

    start_pose_config = viewer_config.get("start_pose", {})
    print("[slowfast] calling sim.reset()...")
    initial_obs = sim.reset(
        {
            "instruction": args.instruction or str(skill_config.get("instruction", "Navigate to the target.")),
            "start_pose": {
                "x": float(start_pose_config.get("x", 0.0)),
                "y": float(start_pose_config.get("y", 0.0)),
                "z": float(start_pose_config.get("z", 0.5)),
                "yaw": math.radians(float(start_pose_config.get("yaw_deg", 0.0))),
            },
        }
    )
    print(f"[slowfast] sim.reset() done, initial pose={initial_obs.pose.to_dict()}")

    skill = OmniNavSlowFastPolicy(skill_config)
    print(f"[slowfast] skill server_url: {skill.server_url}")
    print("[slowfast] calling skill.health()...")
    health = skill.health()
    print(f"[slowfast] skill.health() returned: {health}")
    if health.get("ok") is False:
        raise SystemExit(f"OmniNav slow-fast server not ready: {health}")
    print("[slowfast] calling skill.reset()...")
    skill.reset()
    print("[slowfast] skill.reset() done")

    controller = LocalController({"waypoint_lookahead_index": 0})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "omninav_slowfast_isaac_loop.jsonl"
    print(f"[slowfast] output dir: {out_dir}")
    print(f"[slowfast] trace path: {trace_path}")

    obs = initial_obs
    instruction = args.instruction or str(skill_config.get("instruction", "Navigate to the target."))
    print(f"[slowfast] entering main loop, max_steps={args.max_steps}")
    trace = trace_path.open("w", encoding="utf-8")
    try:
        for step in range(int(args.max_steps)):
            print(f"[slowfast] loop step {step} begin, sim.is_running={sim.is_running}")
            if not sim.is_running:
                print(f"[slowfast] simulator closed at step {step}; stopping.")
                break

            scan = sim.get_lidar_data()
            print(f"[slowfast] step {step} lidar scan enabled={getattr(scan, 'enabled', False)}")
            if scan is None:
                raise RuntimeError("IsaacSim LiDAR is not available; check lidar config")

            frontier_result = helpers.update_frontier_from_scan(
                frontier,
                scan,
                frontier_pose_from_observation(obs),
                lidar_config,
            )
            if frontier_result is not None and step % max(1, int(args.save_every)) == 0:
                helpers.save_frontier_grid_png(frontier_result, frontier.output_path, frontier.image_scale)
                helpers.save_frontier_debug_masks(frontier_result, frontier)

            request = build_request(
                obs=obs,
                frontier_result=frontier_result,
                sim_config=sim_config,
                instruction=instruction,
            )
            t0 = time.monotonic()
            response = skill.act(request)
            skill_latency = time.monotonic() - t0
            target_pose = response.waypoint_plan[-1] if response.waypoint_plan else None
            overlay_path = None
            if frontier_result is not None:
                overlay_path = out_dir / f"occmap_slowfast_step_{step:04d}.png"
                save_occmap_overlay_png(
                    frontier_result=frontier_result,
                    response=response,
                    odom_yaw=obs.pose.yaw,
                    output_path=overlay_path,
                    helpers=helpers,
                    scale=frontier.image_scale,
                )
                save_occmap_overlay_png(
                    frontier_result=frontier_result,
                    response=response,
                    odom_yaw=obs.pose.yaw,
                    output_path=out_dir / "occmap_slowfast_latest.png",
                    helpers=helpers,
                    scale=frontier.image_scale,
                )

            print(
                f"[slowfast] step={step} frontiers={len(request.metadata['frontiers'])} "
                f"latency={skill_latency:.3f}s stop={response.stop} "
                f"waypoints={len(response.waypoint_plan)} arrive={response.arrive_pred:.3f}"
            )

            if response.service_error:
                print(f"[slowfast] step={step} service error: {response.service_error}; exiting.")
                return 2
            if response.stop:
                print(f"[slowfast] step={step} response.stop=True; exiting.")
                return 0

            if target_pose is None:
                print(f"[slowfast] step={step} no target_pose; skipping drive.")
                continue

            print(f"[slowfast] step={step} driving to target_pose={serializable_pose(target_pose)}")
            drive_start = time.monotonic()
            target_reached = False
            target_timed_out = False
            drive_elapsed_sec = 0.0
            drive_steps = 0
            while True:
                if not sim.is_running:
                    print(f"[slowfast] simulator closed during drive at step {step}; stopping.")
                    break
                target_distance_m = obs.pose.distance_to(target_pose)
                if drive_steps >= MIN_TARGET_DRIVE_STEPS and target_distance_m <= TARGET_REACHED_RADIUS_M:
                    target_reached = True
                    print(f"[slowfast] step={step} target reached (dist={target_distance_m:.3f}m)")
                    break
                drive_elapsed_sec = time.monotonic() - drive_start
                if drive_steps >= MIN_TARGET_DRIVE_STEPS and drive_elapsed_sec >= TARGET_TIMEOUT_SEC:
                    target_timed_out = True
                    print(f"[slowfast] step={step} drive timed out (dist={target_distance_m:.3f}m)")
                    break

                command = controller.update(response)
                obs = sim.step(command)
                drive_steps += 1

            drive_elapsed_sec = time.monotonic() - drive_start
            target_distance_m = obs.pose.distance_to(target_pose)
            target_reached = target_distance_m <= TARGET_REACHED_RADIUS_M

            trace.write(
                json.dumps(
                    {
                        "step": step,
                        "pose": obs.pose.to_dict(),
                        "frontier_count": len(request.metadata["frontiers"]),
                        "skill_latency_sec": skill_latency,
                        "response_stop": response.stop,
                        "arrive_pred": response.arrive_pred,
                        "target_pose": serializable_pose(target_pose),
                        "target_distance_m": target_distance_m,
                        "target_reached": target_reached,
                        "target_timed_out": target_timed_out,
                        "drive_elapsed_sec": drive_elapsed_sec,
                        "drive_steps": drive_steps,
                        "occmap_overlay_png": str(overlay_path) if overlay_path is not None else None,
                        "service_error": response.service_error,
                        "reason": response.reason,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            trace.flush()

        return 0
    except Exception:
        traceback.print_exc()
        raise
    finally:
        print("[slowfast] closing trace, sim and frontier...")
        trace.close()
        sim.close()
        frontier.mapper.close()
        print(f"[slowfast] trace written to {trace_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an IsaacSim loop smoke test for OmniNav slow-fast")
    parser.add_argument("--sim-config", default=str(DEFAULT_SIM_CONFIG))
    parser.add_argument("--skill-config", default=str(DEFAULT_SKILL_CONFIG))
    parser.add_argument("--camera-config", default=str(DEFAULT_CAMERA_CONFIG))
    parser.add_argument("--server-url", default="")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "out" / "tests" / "omninav_slowfast_isaac_loop"))
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--instruction", default="")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=None)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
