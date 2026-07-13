#!/usr/bin/env python3
"""Self-contained Habitat-GS keyboard camera viewer.

Run via scripts/tools/launch_habitat_gs_keyboard_camera.sh (needs szj_habitat_gs conda env).

All public pose parameters and outputs use the I2O2I world convention
(ROS / IsaacSim style):
  x = front
  y = left
  z = up
  yaw   = rotation around +z, 0 -> facing +x, positive -> turn left
  pitch = rotation around +y, positive -> look up, negative -> look down
  roll  = rotation around +x

Internal camera control is performed in Habitat-Sim coordinates
(x=right, y=up, z=back, front=-z) so that WASD and arrow keys map
one-to-one with the renderer's native frame.

Controls:
  W/S         move forward/backward
  A/D         strafe left/right
  Q/E         move up/down (camera height)
  Left/Right  yaw left/right (rotate around up axis)
  Up/Down     pitch up/down (rotate around right axis)
  =/-         increase/decrease movement speed
  P           print current pose to console
  Y           save current pose to out/habitat_gs_camera_pose.yaml
  R           reset to initial pose
  ESC or 0    quit

Multi-key input (e.g. holding D while turning with arrows) is supported when
``pynput`` is installed.  If pynput is unavailable the viewer falls back to the
single-key cv2.waitKey behaviour.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

try:
    import pynput.keyboard as _pynput_keyboard
    from pynput.keyboard import Key, Listener

    _PYNPUT_AVAILABLE = True
except Exception:  # pragma: no cover - pynput is optional
    _PYNPUT_AVAILABLE = False
    _pynput_keyboard = None  # type: ignore
    Listener = None  # type: ignore
    Key = None  # type: ignore

# ── Qt / OpenCV setup (must happen before any OpenGL context) ──────────
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("MAGNUM_PLATFORM", "EGL")  # offscreen – avoids GLX/Qt conflict
import cv2  # noqa: E402

# Defer habitat_sim import until after the cv2 window exists (see _build_sim).

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = (
    REPO_ROOT / "assets" / "scenes" / "habitat_gs" / "chagee" / "chagee_yup_fixed.gs.ply"
)
DEFAULT_NAVMESH = (
    REPO_ROOT / "assets" / "scenes" / "habitat_gs" / "chagee" / "chagee_yup_fixed.navmesh"
)

# Coordinate basis: I2O2I (x=front, y=left, z=up) -> Habitat (x=right, y=up, z=back)
_C_I2O2I_TO_HAB = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


class _KeyState:
    """Thread-safe keyboard state tracker backed by pynput.

    Continuous actions (WASD, arrows, QE) read the currently pressed key set.
    Discrete actions (+/- speed, P, Y, R, ESC, 0) trigger once per key press.
    """

    def __init__(self) -> None:
        self._pressed: Set[str] = set()
        self._events: List[str] = []
        self._lock = threading.Lock()

    @staticmethod
    def _normalize(key: Any) -> str | None:
        if key is None:
            return None
        if isinstance(key, _pynput_keyboard.KeyCode):
            char = key.char
            if char is not None:
                return char.lower()
        if hasattr(key, "name"):
            return key.name
        return None

    def on_press(self, key: Any) -> None:
        name = self._normalize(key)
        if name is None:
            return
        with self._lock:
            if name not in self._pressed:
                self._events.append(name)
            self._pressed.add(name)

    def on_release(self, key: Any) -> None:
        name = self._normalize(key)
        if name is None:
            return
        with self._lock:
            self._pressed.discard(name)

    def pressed(self) -> Set[str]:
        with self._lock:
            return set(self._pressed)

    def events(self) -> List[str]:
        with self._lock:
            ev = list(self._events)
            self._events.clear()
            return ev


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
    parser.add_argument("--gpu", type=int, default=2, help="GPU index.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=[4.0, 4.0, -0.7],
        help="Initial I2O2I position [x_front, y_left, z_up].",
    )
    parser.add_argument("--yaw-deg", type=float, default=-90.0, help="Initial I2O2I yaw in degrees (0=facing +x, positive=left).")
    parser.add_argument(
        "--pitch-deg", type=float, default=0.0, help="Initial I2O2I pitch in degrees (positive looks up, negative looks down)."
    )
    parser.add_argument("--roll-deg", type=float, default=0.0, help="Initial I2O2I roll in degrees.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--hfov", type=int, default=90)
    parser.add_argument("--out-pose", type=str, default=str(REPO_ROOT / "out" / "habitat_gs_camera_pose.yaml"))
    parser.add_argument("--snap-to-navmesh", action="store_true", help="Snap each pose to navmesh.")
    return parser.parse_args()


@dataclass
class Pose:
    """I2O2I world-frame pose used by the viewer public interface."""

    x: float  # front, meters
    y: float  # left, meters
    z: float  # up, meters
    yaw: float  # radians around +z, 0 -> facing +x
    pitch: float = 0.0  # radians around +y, positive looks up
    roll: float = 0.0  # radians around +x


def _i2o2i_rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build I2O2I body rotation from Tait-Bryan roll-pitch-yaw angles.

    Convention:
      roll  around +x, positive = clockwise when looking along +x
      pitch around +y, positive = look up (front +x tilts toward +z)
      yaw   around +z, positive = turn left (front +x turns toward +y)

    scipy's intrinsic 'xyz' uses the right-hand rule, so a positive pitch
    around +y actually tilts front toward -z.  We therefore pass -pitch to
    obtain the intuitive "positive pitch looks up" behavior.
    """
    return Rotation.from_euler("xyz", [roll, -pitch, yaw], degrees=False).as_matrix()


def _i2o2i_pose_to_habitat(pose: Pose) -> Tuple[np.ndarray, Rotation]:
    """Convert public I2O2I pose to Habitat internal position and rotation."""
    # Position: I2O2I (x=front, y=left, z=up) -> Habitat (x=right, y=up, z=back)
    position = np.array([-pose.y, pose.z, -pose.x], dtype=np.float64)

    # Rotation: build I2O2I rotation, then express the same physical rotation
    # in Habitat coordinates.
    r_i2 = _i2o2i_rotation_matrix(pose.yaw, pose.pitch, pose.roll)
    r_hab_matrix = _C_I2O2I_TO_HAB @ r_i2 @ _C_I2O2I_TO_HAB.T
    rotation = Rotation.from_matrix(r_hab_matrix)
    return position, rotation


def _habitat_pose_to_i2o2i(position: np.ndarray, rotation: Rotation) -> Pose:
    """Convert Habitat internal position/rotation back to public I2O2I pose."""
    # Position: Habitat -> I2O2I
    x_i2 = -float(position[2])
    y_i2 = -float(position[0])
    z_i2 = float(position[1])

    # Rotation: Habitat -> I2O2I
    r_hab_matrix = rotation.as_matrix()
    r_i2_matrix = _C_I2O2I_TO_HAB.T @ r_hab_matrix @ _C_I2O2I_TO_HAB
    roll, pitch_internal, yaw = Rotation.from_matrix(r_i2_matrix).as_euler("xyz", degrees=False)
    pitch = -pitch_internal
    return Pose(x=x_i2, y=y_i2, z=z_i2, yaw=yaw, pitch=pitch, roll=roll)


def _set_agent_hab(sim: Any, position: np.ndarray, rotation: "Rotation", snap: bool = False) -> Tuple[np.ndarray, "Rotation"]:
    """Set Habitat agent from internal Habitat position/rotation."""
    import habitat_sim
    import quaternion

    pos = position.copy()
    if snap and sim.pathfinder.is_loaded:
        snapped = sim.pathfinder.snap_point(np.array(pos, dtype=np.float32))
        if np.isfinite(snapped).all():
            pos = np.array(snapped, dtype=np.float64)

    agent = sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.array(pos, dtype=np.float32)
    q = rotation.as_quat()  # scipy returns [x, y, z, w]; Habitat expects [w, x, y, z]
    state.rotation = quaternion.quaternion(q[3], q[0], q[1], q[2])
    agent.set_state(state)
    return pos, rotation


def _get_agent_hab(sim: Any) -> Tuple[np.ndarray, Rotation]:
    """Get Habitat agent internal position/rotation."""
    state = sim.get_agent(0).get_state()
    position = np.array(state.position, dtype=np.float64)
    q = state.rotation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
    return position, rotation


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
        f"[pose] x={pose.x:.4f}, y={pose.y:.4f}, z={pose.z:.4f}, "
        f"yaw={math.degrees(pose.yaw):.2f}, pitch={math.degrees(pose.pitch):.2f}, "
        f"roll={math.degrees(pose.roll):.2f}"
    )
    print(
        "[start_pose yaml]\n"
        "start_pose:\n"
        f"  x: {pose.x:.4f}\n"
        f"  y: {pose.y:.4f}\n"
        f"  z: {pose.z:.4f}\n"
        f"  yaw: {pose.yaw:.4f}\n"
        f"  pitch: {pose.pitch:.4f}\n"
        f"  roll: {pose.roll:.4f}"
    )


def _save_pose(pose: Pose, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "start_pose": {
                    "x": float(pose.x),
                    "y": float(pose.y),
                    "z": float(pose.z),
                    "yaw": float(pose.yaw),
                    "pitch": float(pose.pitch),
                    "roll": float(pose.roll),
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
    window_name = "Habitat-GS Keyboard Camera"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width, args.height)
    # Show a placeholder frame so the window is mapped to the display.
    cv2.imshow(window_name, np.zeros((args.height, args.width, 3), dtype=np.uint8))
    cv2.waitKey(1)

    initial_pose = Pose(
        x=args.camera_pos[0],
        y=args.camera_pos[1],
        z=args.camera_pos[2],
        yaw=math.radians(args.yaw_deg),
        pitch=math.radians(args.pitch_deg),
        roll=math.radians(args.roll_deg),
    )
    pose = Pose(
        initial_pose.x,
        initial_pose.y,
        initial_pose.z,
        initial_pose.yaw,
        initial_pose.pitch,
        initial_pose.roll,
    )

    sim = None
    try:
        sim = _build_sim(args)
        hab_position, hab_rotation = _i2o2i_pose_to_habitat(pose)
        hab_position, _ = _set_agent_hab(sim, hab_position, hab_rotation, snap=args.snap_to_navmesh)
        pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)

        print(f"[viewer] Scene: {args.scene}")
        print("[viewer] Controls: WASD move, QE up/down, arrows yaw/pitch, +/- speed")
        print("[viewer] P=print pose, Y=save pose, R=reset, ESC/0=quit")

        key_state = _KeyState()
        listener = None
        if _PYNPUT_AVAILABLE:
            try:
                listener = Listener(on_press=key_state.on_press, on_release=key_state.on_release)
                listener.start()
                print("[viewer] pynput keyboard listener started (multi-key supported)")
            except Exception as exc:
                print(f"[viewer] Warning: pynput listener failed ({exc}); falling back to single-key input")
        else:
            print("[viewer] Warning: pynput not available; multi-key input disabled")

        move_speed = 3.0
        rot_speed = 3.0
        target_dt = 1.0 / 30.0
        last_time = time.monotonic()

        while True:
            loop_start = time.monotonic()
            dt = max(0.0, min(loop_start - last_time, 0.1))
            last_time = loop_start

            rgb = _get_rgb(sim, args.width, args.height)
            cv2.imshow(window_name, rgb)
            cv2_key = cv2.waitKey(1) & 0xFF  # keeps cv2 window responsive; also used as fallback input

            dfwd, dright, dup, dyaw, dpitch = 0.0, 0.0, 0.0, 0.0, 0.0

            if listener is not None:
                # Multi-key input via pynput: movement can combine WASD + arrows + QE.
                pressed = key_state.pressed()
                if "w" in pressed:
                    dfwd += move_speed * dt
                if "s" in pressed:
                    dfwd -= move_speed * dt
                if "a" in pressed:
                    dright -= move_speed * dt  # negative right = left
                if "d" in pressed:
                    dright += move_speed * dt
                if "q" in pressed:
                    dup += move_speed * dt
                if "e" in pressed:
                    dup -= move_speed * dt
                if "left" in pressed:
                    dyaw += rot_speed * dt
                if "right" in pressed:
                    dyaw -= rot_speed * dt
                if "up" in pressed:
                    dpitch += rot_speed * dt
                if "down" in pressed:
                    dpitch -= rot_speed * dt

                # Discrete actions trigger once per key press.
                for event in key_state.events():
                    if event in {"esc", "0"}:
                        raise SystemExit
                    elif event in {"=", "+", "plus"}:
                        move_speed = min(move_speed * 1.2, 10.0)
                        print(f"[viewer] move_speed={move_speed:.2f}")
                    elif event == "-":
                        move_speed = max(move_speed / 1.2, 0.05)
                        print(f"[viewer] move_speed={move_speed:.2f}")
                    elif event == "p":
                        hab_position, hab_rotation = _get_agent_hab(sim)
                        pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)
                        _print_pose(pose)
                    elif event == "y":
                        hab_position, hab_rotation = _get_agent_hab(sim)
                        pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)
                        _save_pose(pose, Path(args.out_pose))
                    elif event == "r":
                        pose = Pose(
                            initial_pose.x,
                            initial_pose.y,
                            initial_pose.z,
                            initial_pose.yaw,
                            initial_pose.pitch,
                            initial_pose.roll,
                        )
                        hab_position, hab_rotation = _i2o2i_pose_to_habitat(pose)
                        hab_position, _ = _set_agent_hab(sim, hab_position, hab_rotation, snap=args.snap_to_navmesh)
                        pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)
                        print("[viewer] Reset to initial pose")
            else:
                # Fallback single-key input via cv2.waitKey (original behaviour).
                if cv2_key == 27 or cv2_key == ord("0"):
                    break
                elif cv2_key == ord("w"):
                    dfwd = move_speed * dt
                elif cv2_key == ord("s"):
                    dfwd = -move_speed * dt
                elif cv2_key == ord("a"):
                    dright = -move_speed * dt
                elif cv2_key == ord("d"):
                    dright = move_speed * dt
                elif cv2_key == ord("q"):
                    dup = move_speed * dt
                elif cv2_key == ord("e"):
                    dup = -move_speed * dt
                elif cv2_key == 81:  # left arrow
                    dyaw = rot_speed * dt
                elif cv2_key == 83:  # right arrow
                    dyaw = -rot_speed * dt
                elif cv2_key == 82:  # up arrow
                    dpitch = rot_speed * dt
                elif cv2_key == 84:  # down arrow
                    dpitch = -rot_speed * dt
                elif cv2_key == ord("=") or cv2_key == ord("+"):
                    move_speed = min(move_speed * 1.2, 10.0)
                    print(f"[viewer] move_speed={move_speed:.2f}")
                elif cv2_key == ord("-"):
                    move_speed = max(move_speed / 1.2, 0.05)
                    print(f"[viewer] move_speed={move_speed:.2f}")
                elif cv2_key == ord("p"):
                    hab_position, hab_rotation = _get_agent_hab(sim)
                    pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)
                    _print_pose(pose)
                elif cv2_key == ord("y"):
                    hab_position, hab_rotation = _get_agent_hab(sim)
                    pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)
                    _save_pose(pose, Path(args.out_pose))
                elif cv2_key == ord("r"):
                    pose = Pose(
                        initial_pose.x,
                        initial_pose.y,
                        initial_pose.z,
                        initial_pose.yaw,
                        initial_pose.pitch,
                        initial_pose.roll,
                    )
                    hab_position, hab_rotation = _i2o2i_pose_to_habitat(pose)
                    hab_position, _ = _set_agent_hab(sim, hab_position, hab_rotation, snap=args.snap_to_navmesh)
                    pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)
                    print("[viewer] Reset to initial pose")

            if any(abs(v) > 1e-9 for v in (dfwd, dright, dup, dyaw, dpitch)):
                # ── Apply movement in Habitat camera frame ─────────────
                # Habitat default camera frame: front = -z, right = +x, up = +y.
                front = hab_rotation.apply(np.array([0.0, 0.0, -1.0]))
                right = hab_rotation.apply(np.array([1.0, 0.0, 0.0]))
                up = hab_rotation.apply(np.array([0.0, 1.0, 0.0]))

                hab_position += front * dfwd + right * dright + up * dup

                # ── Apply rotation in Habitat world frame ──────────────
                # Standard FPS mapping:
                #   left/right = yaw around world up (y)
                #   up/down    = pitch around camera body right (x)
                # Pitch uses hab_rotation * R_x so the rotation axis follows the
                # camera after yaw; yaw uses R_y * hab_rotation so it stays
                # aligned with world up regardless of pitch.
                if abs(dyaw) > 1e-9:
                    hab_rotation = Rotation.from_euler("y", dyaw, degrees=False) * hab_rotation
                if abs(dpitch) > 1e-9:
                    hab_rotation = hab_rotation * Rotation.from_euler("x", dpitch, degrees=False)

                hab_position, _ = _set_agent_hab(sim, hab_position, hab_rotation, snap=args.snap_to_navmesh)
                pose = _habitat_pose_to_i2o2i(hab_position, hab_rotation)

            sleep_s = target_dt - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    finally:
        if listener is not None:
            listener.stop()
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
