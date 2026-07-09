#!/usr/bin/env python3
"""Self-contained Habitat-GS keyboard camera viewer.

Run via scripts/tools/launch_habitat_gs_keyboard_camera.sh (needs szj_habitat_gs conda env).

Controls (focus the OpenCV window):
  W/S         move forward/backward
  A/D         strafe left/right
  Q/E         move up/down (camera height)
  Left/Right  yaw left/right
  =/-         increase/decrease movement speed
  P           print current pose to console
  Y           save current pose to out/habitat_gs_camera_pose.yaml
  R           reset to initial pose
  ESC or 0    quit
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import yaml

# ── Qt / OpenCV setup (must happen before any OpenGL context) ──────────
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("MAGNUM_PLATFORM", "EGL")  # offscreen – avoids GLX/Qt conflict
import cv2  # noqa: E402

# Defer habitat_sim import until after the cv2 window exists (see _build_sim).

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = REPO_ROOT / "assets" / "scenes" / "habitat_gs" / "scene56" / "scene56.gs.ply"
DEFAULT_NAVMESH = REPO_ROOT / "assets" / "scenes" / "habitat_gs" / "scene56" / "scene56.navmesh"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keyboard-control a camera in Habitat-GS.")
    parser.add_argument("--scene", type=str, default=str(DEFAULT_SCENE), help="Path to .gs.ply scene.")
    parser.add_argument(
        "--scene-dataset-config",
        type=str,
        default="default",
        help="Scene dataset config file, or 'default'.",
    )
    parser.add_argument("--navmesh", type=str, default=str(DEFAULT_NAVMESH), help="Path to navmesh.")
    parser.add_argument("--no-navmesh", action="store_true", help="Do not load navmesh.")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=[-4.6695, 3.8834, -0.9022],
        help="Initial position [x, y, height_y]. y here is the z-coordinate in Habitat (forward axis).",
    )
    parser.add_argument("--yaw-deg", type=float, default=87.12, help="Initial yaw in degrees.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--hfov", type=int, default=90)
    parser.add_argument("--out-pose", type=str, default=str(REPO_ROOT / "out" / "habitat_gs_camera_pose.yaml"))
    parser.add_argument("--snap-to-navmesh", action="store_true", help="Snap each pose to navmesh.")
    return parser.parse_args()


@dataclass
class Pose:
    x: float
    y: float  # this is Habitat z (forward)
    height_y: float  # this is Habitat y (up)
    yaw: float  # radians, front=-Z (Habitat z, mapped to pose.y)


def _yaw_to_quat_wxyz(yaw: float) -> List[float]:
    half = yaw / 2.0
    return [math.cos(half), 0.0, math.sin(half), 0.0]


def _quat_wxyz_to_yaw(q: List[float]) -> float:
    w, x, y, z = q
    siny = 2.0 * (w * y - z * x)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def _set_agent_pose(sim: Any, pose: Pose, snap: bool = False) -> None:
    import habitat_sim
    import quaternion

    position = [float(pose.x), float(pose.height_y), float(pose.y)]
    rotation = _yaw_to_quat_wxyz(pose.yaw)

    if snap and sim.pathfinder.is_loaded:
        snapped = sim.pathfinder.snap_point(np.array(position, dtype=np.float32))
        position = [float(snapped[0]), float(pose.height_y), float(snapped[2])]

    agent = sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.array(position, dtype=np.float32)
    state.rotation = quaternion.quaternion(rotation[0], rotation[1], rotation[2], rotation[3])
    agent.set_state(state)


def _get_agent_pose(sim: Any) -> Pose:
    agent = sim.get_agent(0)
    state = agent.get_state()
    position = state.position
    rotation = state.rotation
    return Pose(
        x=float(position[0]),
        y=float(position[2]),
        height_y=float(position[1]),
        yaw=_quat_wxyz_to_yaw([rotation.w, rotation.x, rotation.y, rotation.z]),
    )


def _get_rgb(sim: Any, width: int, height: int) -> np.ndarray:
    obs = sim.get_sensor_observations()
    rgb = obs.get("color_sensor")
    if rgb is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    rgb = np.asarray(rgb)
    if rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = (rgb * 255).clip(0, 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb.astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _print_pose(pose: Pose) -> None:
    print(
        f"[pose] x={pose.x:.4f}, y={pose.y:.4f}, height_y={pose.height_y:.4f}, "
        f"yaw={math.degrees(pose.yaw):.2f} deg ({pose.yaw:.4f} rad)"
    )
    print(
        "[start_pose yaml]\n"
        "start_pose:\n"
        f"  x: {pose.x:.4f}\n"
        f"  y: {pose.y:.4f}\n"
        f"  z: {pose.height_y:.4f}\n"
        f"  yaw: {pose.yaw:.4f}"
    )


def _save_pose(pose: Pose, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "start_pose": {
                    "x": float(pose.x),
                    "y": float(pose.y),
                    "z": float(pose.height_y),
                    "yaw": float(pose.yaw),
                }
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )
    print(f"[pose] Saved to {out_path}")


def _build_sim(args: argparse.Namespace) -> Any:
    """Create the Habitat-Sim simulator.  Call AFTER the cv2 window exists."""
    import habitat_sim
    import habitat_sim.utils.settings

    # Route Magnum/EGL to the requested GPU.
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("EGL_DEVICE_ID", str(args.gpu))

    scene_dataset = args.scene_dataset_config if args.scene_dataset_config != "default" else "default"
    navmesh_path = None if args.no_navmesh else args.navmesh

    settings = habitat_sim.utils.settings.default_sim_settings.copy()
    settings["scene"] = args.scene
    settings["scene_dataset_config_file"] = scene_dataset
    settings["default_agent_navmesh"] = False
    settings["enable_physics"] = False
    settings["seed"] = args.seed
    settings["width"] = args.width
    settings["height"] = args.height
    settings["hfov"] = args.hfov
    settings["color_sensor"] = True
    settings["depth_sensor"] = True
    settings["semantic_sensor"] = False

    cfg = habitat_sim.utils.settings.make_cfg(settings)
    sim = habitat_sim.Simulator(cfg)

    if navmesh_path and Path(navmesh_path).is_file():
        sim.pathfinder.load_nav_mesh(navmesh_path)
        print(f"[viewer] Loaded navmesh: {navmesh_path}")
    else:
        print(f"[viewer] Navmesh not loaded: {navmesh_path}")

    return sim


def main() -> int:
    args = _parse_args()
    if not Path(args.scene).is_file():
        raise SystemExit(f"Scene file not found: {args.scene}")

    # ── Create the cv2 window BEFORE importing habitat_sim ──────────
    # This ensures Qt's GLX context is established first; Magnum then uses
    # EGL offscreen (MAGNUM_PLATFORM=EGL) and does not conflict.
    window_name = "Habitat-GS Keyboard Camera"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width, args.height)
    # Show a placeholder frame so the window is mapped to the display.
    cv2.imshow(window_name, np.zeros((args.height, args.width, 3), dtype=np.uint8))
    cv2.waitKey(1)

    initial_pose = Pose(
        x=args.camera_pos[0],
        y=args.camera_pos[1],
        height_y=args.camera_pos[2],
        yaw=math.radians(args.yaw_deg),
    )
    pose = Pose(initial_pose.x, initial_pose.y, initial_pose.height_y, initial_pose.yaw)

    sim = None
    try:
        sim = _build_sim(args)
        _set_agent_pose(sim, pose, snap=args.snap_to_navmesh)
        pose = _get_agent_pose(sim)

        print(f"[viewer] Scene: {args.scene}")
        print("[viewer] Controls: WASD move, QE up/down, arrows yaw, +/- speed")
        print("[viewer] P=print pose, Y=save pose, R=reset, ESC/0=quit")

        move_speed = 1.0
        rot_speed = 3.0
        target_dt = 1.0 / 30.0
        last_time = time.monotonic()

        while True:
            loop_start = time.monotonic()
            dt = max(0.0, min(loop_start - last_time, 0.1))
            last_time = loop_start

            rgb = _get_rgb(sim, args.width, args.height)
            cv2.imshow(window_name, rgb)
            key = cv2.waitKey(1) & 0xFF

            dx, dy, dh, dyaw = 0.0, 0.0, 0.0, 0.0

            if key == 27 or key == ord("0"):
                break
            elif key == ord("w"):
                dx = move_speed * dt
            elif key == ord("s"):
                dx = -move_speed * dt
            elif key == ord("a"):
                dy = -move_speed * dt
            elif key == ord("d"):
                dy = move_speed * dt
            elif key == ord("q"):
                dh = move_speed * dt
            elif key == ord("e"):
                dh = -move_speed * dt
            elif key == 81:  # left arrow
                dyaw = rot_speed * dt
            elif key == 83:  # right arrow
                dyaw = -rot_speed * dt
            elif key == ord("=") or key == ord("+"):
                move_speed = min(move_speed * 1.2, 10.0)
                print(f"[viewer] move_speed={move_speed:.2f}")
            elif key == ord("-"):
                move_speed = max(move_speed / 1.2, 0.05)
                print(f"[viewer] move_speed={move_speed:.2f}")
            elif key == ord("p"):
                _print_pose(pose)
            elif key == ord("y"):
                _save_pose(pose, Path(args.out_pose))
            elif key == ord("r"):
                pose = Pose(initial_pose.x, initial_pose.y, initial_pose.height_y, initial_pose.yaw)
                _set_agent_pose(sim, pose, snap=args.snap_to_navmesh)
                pose = _get_agent_pose(sim)
                print("[viewer] Reset to initial pose")

            if any(abs(v) > 1e-9 for v in (dx, dy, dh, dyaw)):
                yaw = pose.yaw
                # yaw=0 faces -Z (pose.y).  Forward = (-sin(yaw), -cos(yaw)), Right = (cos(yaw), -sin(yaw))
                pose.x += -math.sin(yaw) * dx + math.cos(yaw) * dy
                pose.y += -math.cos(yaw) * dx - math.sin(yaw) * dy
                pose.height_y += dh
                pose.yaw += dyaw
                _set_agent_pose(sim, pose, snap=args.snap_to_navmesh)
                pose = _get_agent_pose(sim)

            sleep_s = target_dt - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    finally:
        cv2.destroyAllWindows()
        if sim is not None:
            sim.close()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped")
        sys.exit(0)
