#!/usr/bin/env python3
"""Self-contained IsaacSim keyboard camera viewer.

Run via scripts/tools/launch_isaac_keyboard_camera.sh (needs IsaacSim python.sh).

Controls (focus the OpenCV window):
  W/S         move forward/backward
  A/D         strafe left/right
  Q/E         move up/down
  Left/Right  yaw left/right
  Up/Down     pitch up/down
  =/-         increase/decrease movement speed
  P           print current pose to console
  Y           save current pose to out/isaac_camera_pose.yaml
  R           reset to initial pose
  ESC or 0    quit
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_USD = REPO_ROOT / "assets" / "scenes" / "test01" / "test01.usd"
DEFAULT_CAMERA_PRIM = "/World/KeyboardCamera"
DEFAULT_FOCAL_LENGTH_MM = 18.14756


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keyboard-control a ghost camera in IsaacSim.")
    parser.add_argument("--usd-path", type=str, default=str(DEFAULT_USD), help="Path to USD scene.")
    parser.add_argument("--headless", action="store_true", help="Run without GUI.")
    parser.add_argument("--gpu", type=int, default=2, help="GPU index.")
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 1.5],
        help="Initial camera position [x, y, z].",
    )
    parser.add_argument(
        "--camera-rot",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Initial camera rotation [roll, pitch, yaw] in degrees.",
    )
    parser.add_argument("--width", type=int, default=640, help="Camera width.")
    parser.add_argument("--height", type=int, default=480, help="Camera height.")
    parser.add_argument("--hfov", type=float, default=90.0, help="Horizontal FOV in degrees.")
    parser.add_argument("--physics-dt", type=float, default=0.005)
    parser.add_argument("--rendering-dt", type=float, default=0.02)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--out-pose", type=str, default=str(REPO_ROOT / "out" / "isaac_camera_pose.yaml"))
    return parser.parse_args()


def _euler_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _normalize_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


@dataclass
class CameraPose:
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


@dataclass
class CameraAction:
    forward: float = 0.0
    strafe: float = 0.0
    vertical: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


def _apply_action(pose: CameraPose, action: CameraAction) -> None:
    yaw_rad = math.radians(pose.yaw)
    # yaw=0 faces +X.  Forward = (cos(yaw), sin(yaw)), Right = (sin(yaw), -cos(yaw))
    dx_fwd = math.cos(yaw_rad)
    dy_fwd = math.sin(yaw_rad)
    dx_right = math.sin(yaw_rad)
    dy_right = -math.cos(yaw_rad)

    pose.x += dx_fwd * action.forward + dx_right * action.strafe
    pose.y += dy_fwd * action.forward + dy_right * action.strafe
    pose.z += action.vertical
    pose.pitch = _normalize_angle_deg(pose.pitch - action.pitch)
    pose.yaw = _normalize_angle_deg(pose.yaw + action.yaw)


def _camera_aperture_for_hfov(hfov_deg: float, width: int, height: int) -> tuple[float, float]:
    horizontal = 2.0 * DEFAULT_FOCAL_LENGTH_MM * math.tan(math.radians(hfov_deg * 0.5))
    vertical = horizontal * float(height) / float(width)
    return horizontal, vertical


def _load_simulation_app(headless: bool, gpu_id: int, width: int, height: int) -> Any:
    try:
        from isaacsim import SimulationApp
    except ImportError:
        try:
            from omni.isaac.kit import SimulationApp  # type: ignore[no-redef]
        except ImportError as exc:
            raise SystemExit("Isaac Sim Python is required. Run with IsaacSim's python.sh.") from exc

    return SimulationApp(
        {
            "headless": headless,
            "multi_gpu": False,
            "active_gpu": gpu_id,
            "width": width,
            "height": height,
        }
    )


def _create_camera(
    prim_path: str,
    pose: CameraPose,
    width: int,
    height: int,
    hfov_deg: float,
    headless: bool,
) -> Any:
    from omni.isaac.sensor import Camera
    from pxr import UsdGeom

    camera = Camera(
        prim_path=prim_path,
        position=np.array([pose.x, pose.y, pose.z], dtype=np.float64),
        orientation=_euler_to_quat_wxyz(pose.roll, pose.pitch, pose.yaw),
        frequency=20,
        resolution=(width, height),
    )

    cam_api = UsdGeom.Camera(camera.prim)
    h_aper, v_aper = _camera_aperture_for_hfov(hfov_deg, width, height)
    cam_api.GetFocalLengthAttr().Set(DEFAULT_FOCAL_LENGTH_MM)
    cam_api.GetHorizontalApertureAttr().Set(h_aper)
    cam_api.GetVerticalApertureAttr().Set(v_aper)
    cam_api.GetClippingRangeAttr().Set((0.05, 1000.0))

    camera.initialize()

    if not headless:
        try:
            from omni.kit.viewport.utility import get_active_viewport
            get_active_viewport().camera_path = prim_path
            print(f"[viewer] Viewport camera set to {prim_path}")
        except Exception as exc:
            print(f"[viewer] Could not set viewport camera: {exc}")

    return camera


def _get_camera_rgb(camera: Any, width: int, height: int) -> np.ndarray:
    import cv2

    rgba = camera.get_rgba()
    if rgba is None or rgba.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    rgb = np.asarray(rgba)
    if rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _print_pose(pose: CameraPose) -> None:
    print(
        f"[pose] x={pose.x:.4f}, y={pose.y:.4f}, z={pose.z:.4f}, "
        f"roll={pose.roll:.2f}, pitch={pose.pitch:.2f}, yaw={pose.yaw:.2f}"
    )
    print(
        "[start_pose yaml]\n"
        "start_pose:\n"
        f"  x: {pose.x:.4f}\n"
        f"  y: {pose.y:.4f}\n"
        f"  z: {pose.z:.4f}\n"
        f"  yaw: {math.radians(pose.yaw):.4f}  # deg={pose.yaw:.2f}"
    )


def _save_pose(pose: CameraPose, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "start_pose": {
                    "x": float(pose.x),
                    "y": float(pose.y),
                    "z": float(pose.z),
                    "yaw": float(math.radians(pose.yaw)),
                }
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )
    print(f"[pose] Saved to {out_path}")


def main() -> int:
    import cv2

    args = _parse_args()
    usd_path = Path(args.usd_path).expanduser().resolve()
    if not usd_path.is_file():
        raise SystemExit(f"USD file not found: {usd_path}")

    initial_pose = CameraPose(
        x=args.camera_pos[0],
        y=args.camera_pos[1],
        z=args.camera_pos[2],
        roll=args.camera_rot[0],
        pitch=args.camera_rot[1],
        yaw=args.camera_rot[2],
    )
    pose = CameraPose(
        initial_pose.x,
        initial_pose.y,
        initial_pose.z,
        initial_pose.roll,
        initial_pose.pitch,
        initial_pose.yaw,
    )

    # ── Create the cv2 window BEFORE SimulationApp to avoid GL context conflicts ──
    window_name = "IsaacSim Keyboard Camera"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width, args.height)
    cv2.imshow(window_name, np.zeros((args.height, args.width, 3), dtype=np.uint8))
    cv2.waitKey(1)

    sim_app = None
    try:
        sim_app = _load_simulation_app(args.headless, args.gpu, args.width, args.height)

        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import open_stage

        open_stage(str(usd_path))
        world = World(
            stage_units_in_meters=1.0,
            physics_dt=args.physics_dt,
            rendering_dt=args.rendering_dt,
        )

        camera = _create_camera(
            prim_path=DEFAULT_CAMERA_PRIM,
            pose=pose,
            width=args.width,
            height=args.height,
            hfov_deg=args.hfov,
            headless=args.headless,
        )
        camera.set_world_pose(
            position=np.array([pose.x, pose.y, pose.z], dtype=np.float64),
            orientation=_euler_to_quat_wxyz(pose.roll, pose.pitch, pose.yaw),
        )

        world.reset()
        for _ in range(max(0, args.warmup_steps)):
            world.step(render=not args.headless)

        print(f"[viewer] USD: {usd_path}")
        print("[viewer] Controls: WASD move, QE up/down, arrows yaw/pitch, +/- speed")
        print("[viewer] P=print pose, Y=save pose, R=reset, ESC/0=quit")

        move_speed = 1.0
        rot_speed = 3.0
        target_dt = 1.0 / 30.0
        last_time = time.monotonic()

        while sim_app.is_running():
            loop_start = time.monotonic()
            dt = max(0.0, min(loop_start - last_time, 0.1))
            last_time = loop_start

            rgb = _get_camera_rgb(camera, args.width, args.height)
            cv2.imshow(window_name, rgb)
            key = cv2.waitKey(1) & 0xFF

            action = CameraAction()

            if key == 27 or key == ord("0"):
                break
            elif key == ord("w"):
                action.forward = move_speed * dt
            elif key == ord("s"):
                action.forward = -move_speed * dt
            elif key == ord("a"):
                action.strafe = -move_speed * dt
            elif key == ord("d"):
                action.strafe = move_speed * dt
            elif key == ord("q"):
                action.vertical = move_speed * dt
            elif key == ord("e"):
                action.vertical = -move_speed * dt
            elif key == 81:  # left arrow
                action.yaw = rot_speed * dt
            elif key == 83:  # right arrow
                action.yaw = -rot_speed * dt
            elif key == 82:  # up arrow
                action.pitch = rot_speed * dt
            elif key == 84:  # down arrow
                action.pitch = -rot_speed * dt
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
                pose = CameraPose(
                    initial_pose.x,
                    initial_pose.y,
                    initial_pose.z,
                    initial_pose.roll,
                    initial_pose.pitch,
                    initial_pose.yaw,
                )
                camera.set_world_pose(
                    position=np.array([pose.x, pose.y, pose.z], dtype=np.float64),
                    orientation=_euler_to_quat_wxyz(pose.roll, pose.pitch, pose.yaw),
                )
                print("[viewer] Reset to initial pose")

            if any(abs(v) > 1e-9 for v in (action.forward, action.strafe, action.vertical, action.pitch, action.yaw)):
                _apply_action(pose, action)
                camera.set_world_pose(
                    position=np.array([pose.x, pose.y, pose.z], dtype=np.float64),
                    orientation=_euler_to_quat_wxyz(pose.roll, pose.pitch, pose.yaw),
                )

            world.step(render=not args.headless)

            sleep_s = target_dt - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    finally:
        cv2.destroyAllWindows()
        if sim_app is not None:
            sim_app.close()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped")
        sys.exit(0)
