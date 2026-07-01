#!/usr/bin/env python3
"""Launch Isaac Sim and drive a viewport camera from remote Xbox UDP packets.

The matching client sends compact JSON packets like:

    {"lx":0.0,"ly":-1.0,"rx":0.2,"lb":false,"rb":true,"seq":1}

Controls:
  - Left stick X/Y: strafe and move forward/back.
  - Right stick X: yaw.
  - LB/RB: descend/ascend.
  - LT/RT: optional speed multipliers.
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_FOCAL_LENGTH_MM = 18.14756
DEFAULT_SIM_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sim" / "isaac_3dgs.yaml"
DEFAULT_CAMERA_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sim" / "camera.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_camera_config() -> dict[str, Any]:
    return load_yaml(DEFAULT_CAMERA_CONFIG)


def load_sim_config() -> dict[str, Any]:
    return load_yaml(DEFAULT_SIM_CONFIG)


@dataclass
class GamepadState:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    lb: bool = False
    rb: bool = False
    lt: float = 0.0
    rt: float = 0.0
    seq: int | None = None
    quit: bool = False

    @classmethod
    def zero(cls) -> "GamepadState":
        return cls()


@dataclass
class RunningAverage:
    total_s: float = 0.0
    count: int = 0

    def add(self, value_s: float) -> None:
        self.total_s += float(value_s)
        self.count += 1

    @property
    def mean_ms(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total_s * 1000.0 / float(self.count)


@dataclass
class GroundProbeUpdate:
    distance_m: float | None
    hit_path: str | None
    correction_m: float
    applied: bool


def _clamp(value: Any, low: float, high: float, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _axis(value: Any, deadzone: float) -> float:
    number = _clamp(value, -1.0, 1.0)
    if abs(number) < deadzone:
        return 0.0
    return number


def _trigger(value: Any, deadzone: float) -> float:
    number = _clamp(value, 0.0, 1.0)
    if number < deadzone:
        return 0.0
    return number


def _button(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "pressed"}
    return _clamp(value, 0.0, 1.0) > 0.5


def _field(payload: dict[str, Any], name: str, default: Any = 0.0) -> Any:
    if name in payload:
        return payload[name]
    for section in ("axes", "buttons", "triggers"):
        nested = payload.get(section)
        if isinstance(nested, dict) and name in nested:
            return nested[name]
    return default


def parse_gamepad_packet(raw: bytes, deadzone: float, trigger_deadzone: float) -> GamepadState:
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("UDP packet must be a JSON object")

    seq_value = payload.get("seq")
    try:
        seq = int(seq_value) if seq_value is not None else None
    except (TypeError, ValueError):
        seq = None

    return GamepadState(
        lx=_axis(_field(payload, "lx"), deadzone),
        ly=_axis(_field(payload, "ly"), deadzone),
        rx=_axis(_field(payload, "rx"), deadzone),
        lb=_button(_field(payload, "lb", False)),
        rb=_button(_field(payload, "rb", False)),
        lt=_trigger(_field(payload, "lt"), trigger_deadzone),
        rt=_trigger(_field(payload, "rt"), trigger_deadzone),
        seq=seq,
        quit=_button(payload.get("quit", False)),
    )


class UdpGamepadReceiver:
    """Non-blocking UDP receiver for the JSON packets produced by the client."""

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        client_host: str | None,
        deadzone: float,
        trigger_deadzone: float,
        stale_timeout: float,
    ) -> None:
        self.client_host = client_host
        self.deadzone = deadzone
        self.trigger_deadzone = trigger_deadzone
        self.stale_timeout = stale_timeout

        self.state = GamepadState.zero()
        self.peer: tuple[str, int] | None = None
        self.last_packet_time: float | None = None
        self.connected = False
        self.quit_requested = False
        self._bad_packets = 0

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((bind_host, bind_port))
        self.sock.setblocking(False)

    def close(self) -> None:
        self.sock.close()

    def poll(self, now: float) -> None:
        while True:
            try:
                raw, addr = self.sock.recvfrom(4096)
            except BlockingIOError:
                break

            if self.client_host and addr[0] != self.client_host:
                continue

            try:
                state = parse_gamepad_packet(raw, self.deadzone, self.trigger_deadzone)
            except Exception as exc:
                self._bad_packets += 1
                if self._bad_packets <= 3 or self._bad_packets % 30 == 0:
                    print(f"[udp] Ignored malformed packet from {addr}: {exc}")
                continue

            if addr != self.peer:
                print(f"[udp] Gamepad client connected from {addr[0]}:{addr[1]}")
            self.peer = addr
            self.state = state
            self.last_packet_time = now
            self.connected = True
            if state.quit:
                self.quit_requested = True

        if self.connected and self.last_packet_time is not None:
            if now - self.last_packet_time > self.stale_timeout:
                self.connected = False
                self.state = GamepadState.zero()
                print("[udp] Gamepad client timed out; controls zeroed. Waiting for packets...")

    def active_state(self, now: float) -> GamepadState:
        if self.last_packet_time is None:
            return GamepadState.zero()
        if now - self.last_packet_time > self.stale_timeout:
            return GamepadState.zero()
        return self.state


def _speed_multiplier(state: GamepadState, lt_multiplier: float, rt_multiplier: float) -> float:
    lt_speed = 1.0 + state.lt * (lt_multiplier - 1.0)
    rt_speed = 1.0 + state.rt * (rt_multiplier - 1.0)
    return max(1.0, lt_speed, rt_speed)


def _camera_aperture_for_hfov(hfov_deg: float, width: int, height: int) -> tuple[float, float]:
    horizontal = 2.0 * DEFAULT_FOCAL_LENGTH_MM * math.tan(math.radians(hfov_deg * 0.5))
    vertical = horizontal * float(height) / float(width)
    return horizontal, vertical


def compute_camera_z_correction(
    lidar_distance_m: float | None,
    mount_offset_m: float,
    target_height_m: float,
    deadzone_m: float,
    correction_ratio: float,
) -> float:
    if lidar_distance_m is None:
        return 0.0

    measured_camera_height_m = float(lidar_distance_m) + float(mount_offset_m)
    height_error_m = float(target_height_m) - measured_camera_height_m
    if abs(height_error_m) <= float(deadzone_m):
        return 0.0
    return height_error_m * float(correction_ratio)


def _load_simulation_app(headless: bool, gpu_id: int, width: int, height: int) -> Any:
    try:
        from isaacsim import SimulationApp
    except ImportError:
        try:
            from omni.isaac.kit import SimulationApp  # type: ignore[no-redef]
        except ImportError as exc:
            raise SystemExit(
                "Isaac Sim Python is required. Run this with Isaac Sim's python.sh or python environment."
            ) from exc

    launch_config = {
        "headless": headless,
        "multi_gpu": False,
        "active_gpu": gpu_id,
        "width": int(width),
        "height": int(height),
        "window_width": int(width),
        "window_height": int(height),
    }
    return SimulationApp(launch_config)


def _make_np_array(values: list[float]) -> Any:
    import numpy as np

    return np.array(values, dtype=np.float64)


def ground_probe_origin(pose: Any, mount_offset_m: float) -> list[float]:
    pos, _ = pose.get_pos_rot()
    return [float(pos[0]), float(pos[1]), float(pos[2]) - float(mount_offset_m)]


def raycast_down_distance(origin: list[float], max_range_m: float, scene_query: Any | None = None) -> tuple[float | None, str | None]:
    if scene_query is None:
        import omni.physx

        scene_query = omni.physx.get_physx_scene_query_interface()

    hit = scene_query.raycast_closest(
        (float(origin[0]), float(origin[1]), float(origin[2])),
        (0.0, 0.0, -1.0),
        float(max_range_m),
    )
    if not hit.get("hit"):
        return None, None
    hit_path = hit.get("rigidBody") or hit.get("collision") or hit.get("path")
    return float(hit["distance"]), str(hit_path) if hit_path else None


def update_camera_z_from_ground_probe(
    pose: Any,
    config: dict[str, Any],
    scene_query: Any | None = None,
) -> GroundProbeUpdate:
    origin = ground_probe_origin(pose, float(config["mount_offset_m"]))
    distance_m, hit_path = raycast_down_distance(origin, float(config["max_range_m"]), scene_query=scene_query)
    correction_m = compute_camera_z_correction(
        distance_m,
        mount_offset_m=float(config["mount_offset_m"]),
        target_height_m=float(config["target_height_m"]),
        deadzone_m=float(config["deadzone_m"]),
        correction_ratio=float(config["correction_ratio"]),
    )
    if abs(correction_m) <= 1e-9:
        return GroundProbeUpdate(
            distance_m=distance_m,
            hit_path=hit_path,
            correction_m=0.0,
            applied=False,
        )

    pos, _ = pose.get_pos_rot()
    pose.set_pos(pos[0], pos[1], pos[2] + correction_m)
    return GroundProbeUpdate(
        distance_m=distance_m,
        hit_path=hit_path,
        correction_m=correction_m,
        applied=True,
    )


def _format_optional_m(value: float | None) -> str:
    if value is None:
        return "nan"
    return f"{value:.3f}"


def _format_lidar_array_raw(name: str, value: Any, max_values: int = 8) -> str:
    if value is None:
        return f"{name}=None"

    import numpy as np

    arr = np.asarray(value)
    flat = arr.reshape(-1)
    values: list[str] = []
    for item in flat[:max(0, int(max_values))]:
        scalar = item.item() if hasattr(item, "item") else item
        if isinstance(scalar, float):
            values.append(f"{scalar:.6g}")
        else:
            values.append(str(scalar))
    suffix = ",..." if flat.size > max_values else ""
    return f"{name}=shape={arr.shape} dtype={arr.dtype} values=[{','.join(values)}{suffix}]"


def _format_lidar_raw_debug(scan: Any, max_values: int = 8) -> str:
    summary = scan.summary()
    raw_keys = ",".join(summary.get("raw_keys", ()))
    parts = [
        "[viewer] LiDAR raw "
        f"enabled={summary.get('enabled')} "
        f"time={float(summary.get('time') or 0.0):.6f} "
        f"step={int(summary.get('physics_step') or 0)} "
        f"source={summary.get('source') or '-'} "
        f"rows={int(summary.get('num_rows') or 0)} "
        f"cols={int(summary.get('num_cols') or 0)} "
        f"ticked_cols={int(summary.get('num_cols_in_last_step') or 0)} "
        f"raw_keys=[{raw_keys}]",
        _format_lidar_array_raw("depth", scan.depth, max_values=max_values),
        _format_lidar_array_raw("linear_depth", scan.linear_depth, max_values=max_values),
        _format_lidar_array_raw("azimuth", scan.azimuth, max_values=max_values),
        _format_lidar_array_raw("point_cloud", scan.point_cloud, max_values=max_values),
        _format_lidar_array_raw("intensity", scan.intensity, max_values=max_values),
    ]
    return " ".join(parts)


def create_camera(
    prim_path: str,
    pose: Any,
    width: int,
    height: int,
    hfov_deg: float,
    headless: bool,
) -> Any:
    from omni.isaac.sensor import Camera
    from pxr import UsdGeom
    from i2o2i_nav.sim.isaac.camera import euler_to_quat_wxyz

    camera = Camera(
        prim_path=prim_path,
        position=_make_np_array([pose.x, pose.y, pose.z]),
        orientation=euler_to_quat_wxyz(pose.roll, pose.pitch, pose.yaw),
        frequency=20,
        resolution=(int(width), int(height)),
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

            viewport = get_active_viewport()
            viewport.camera_path = prim_path
            print(f"[viewer] Active viewport camera set to {prim_path}")
        except Exception as exc:
            print(f"[viewer] Could not set active viewport camera: {exc}")

    return camera


def push_camera_pose(camera: Any, pose: Any) -> None:
    position, orientation, dirty = pose.consume_if_dirty()
    if dirty:
        camera.set_world_pose(position=position, orientation=orientation)


def _opencv_viewer_env() -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONEXECUTABLE",
    ):
        env.pop(name, None)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


class LidarOpenCVViewerProcess:
    """Send rendered LiDAR images to a plain Python OpenCV display process."""

    def __init__(self, python_executable: str, window_name: str, image_size_px: int, wait_key_ms: int) -> None:
        self.python_executable = python_executable
        self.window_name = window_name
        self.image_size_px = int(image_size_px)
        self.wait_key_ms = int(wait_key_ms)
        self.process: subprocess.Popen[bytes] | None = None
        self.closed_by_user = False

    def start(self) -> None:
        if self.process is not None:
            return
        script_path = Path(__file__).resolve().with_name("opencv_lidar_viewer.py")
        self.process = subprocess.Popen(
            [
                self.python_executable,
                str(script_path),
                "--width",
                str(self.image_size_px),
                "--height",
                str(self.image_size_px),
                "--window-name",
                self.window_name,
                "--wait-ms",
                str(self.wait_key_ms),
            ],
            stdin=subprocess.PIPE,
            env=_opencv_viewer_env(),
        )

    def send(self, image: Any) -> bool:
        self.start()
        if self.process is None:
            return False
        return_code = self.process.poll()
        if return_code is not None:
            self.closed_by_user = return_code == 0
            return False
        if self.process.stdin is None:
            return False
        try:
            self.process.stdin.write(image.tobytes(order="C"))
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            return_code = self.process.poll()
            self.closed_by_user = return_code == 0
            return False
        return True

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2.0)


def run() -> int:
    sim_config = load_sim_config()
    viewer_config = sim_config["udp_gamepad_camera"]
    udp_config = viewer_config["udp"]
    control_config = viewer_config["controls"]
    height_probe_config = viewer_config["height_probe"]
    start_pose_config = viewer_config["start_pose"]
    sim_camera_config = sim_config["camera"]

    usd_path = Path(sim_config["usd_path"]).expanduser().resolve()
    if not usd_path.is_file():
        raise SystemExit(f"USD file not found: {usd_path}")
    camera_config = load_camera_config()
    collision_config = camera_config["udp_gamepad_camera"]["collision"]

    receiver = UdpGamepadReceiver(
        bind_host=str(udp_config["bind_host"]),
        bind_port=int(udp_config["bind_port"]),
        client_host=udp_config["client_host"],
        deadzone=float(udp_config["deadzone"]),
        trigger_deadzone=float(udp_config["trigger_deadzone"]),
        stale_timeout=float(udp_config["stale_timeout"]),
    )
    print(f"[udp] Listening on {udp_config['bind_host']}:{udp_config['bind_port']}")
    if udp_config["client_host"]:
        print(f"[udp] Accepting packets only from {udp_config['client_host']}")

    sim_app = None
    lidar_viewer: LidarOpenCVViewerProcess | None = None
    lidar_viz_enabled = False
    try:
        sim_app = _load_simulation_app(
            bool(sim_config["headless"]),
            int(sim_config["gpu_id"]),
            int(sim_camera_config["width"]),
            int(sim_camera_config["height"]),
        )

        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import open_stage
        from i2o2i_nav.sim.isaac.camera import CameraAction, CameraPose, apply_camera_action
        from i2o2i_nav.sim.isaac.lidar import (
            CameraBoundPhysXLidar,
            load_lidar_visualization_config,
            render_lidar_scan_opencv,
        )

        open_stage(str(usd_path))
        world = World(
            stage_units_in_meters=1.0,
            physics_dt=float(sim_config["physics_dt"]),
            rendering_dt=float(sim_config["rendering_dt"]),
        )

        pose = CameraPose(
            [
                float(start_pose_config["x"]),
                float(start_pose_config["y"]),
                float(start_pose_config["z"]),
            ],
            [0.0, float(sim_camera_config["pitch_deg"]), float(start_pose_config["yaw_deg"])],
        )
        camera = create_camera(
            prim_path=str(viewer_config["camera_prim"]),
            pose=pose,
            width=int(sim_camera_config["width"]),
            height=int(sim_camera_config["height"]),
            hfov_deg=float(sim_camera_config["hfov_deg"]),
            headless=bool(sim_config["headless"]),
        )
        push_camera_pose(camera, pose)

        lidar = CameraBoundPhysXLidar.from_config_file()
        lidar_viz_config = load_lidar_visualization_config()
        lidar_viz_enabled = bool(lidar_viz_config.enabled)
        if lidar_viz_enabled:
            lidar_viewer = LidarOpenCVViewerProcess(
                python_executable=lidar_viz_config.python_executable,
                window_name=lidar_viz_config.window_name,
                image_size_px=lidar_viz_config.image_size_px,
                wait_key_ms=lidar_viz_config.wait_key_ms,
            )
        if lidar.config.enabled:
            lidar.create(
                str(viewer_config["camera_prim"]),
                world=world,
                camera_position=[pose.x, pose.y, pose.z],
                camera_yaw_deg=pose.yaw,
            )
            print(
                "[viewer] PhysX 2D LiDAR enabled "
                f"prim={lidar.prim_path} mount_z=-{lidar.config.mount_height_m:.3f}m "
                f"range=[{lidar.config.min_range_m:.3f},{lidar.config.max_range_m:.3f}]m "
                f"density={lidar.config.density} freq={lidar.config.frequency_hz:.3f}Hz "
                f"opencv_viz={lidar_viz_enabled}"
            )
        else:
            lidar = None
            lidar_viz_enabled = False

        # RotatingLidarPhysX only produces populated range buffers on rendered steps.
        render_step = (not bool(sim_config["headless"])) or lidar is not None
        world.reset()
        pose.set_pose(pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw)
        push_camera_pose(camera, pose)
        if lidar is not None:
            lidar.set_camera_pose(pose)

        for _ in range(max(0, int(sim_config["warmup_steps"]))):
            world.step(render=render_step)

        print(f"[viewer] USD: {usd_path}")
        print("[viewer] Controls: left stick move/strafe, right stick X yaw, LB down, RB up")
        if float(control_config["lt_multiplier"]) != 1.0 or float(control_config["rt_multiplier"]) != 1.0:
            print("[viewer] LT/RT speed multipliers enabled")

        target_dt = 1.0 / max(float(viewer_config["tick_hz"]), 1.0)
        last_time = time.monotonic()
        last_print = 0.0
        loop_timing = RunningAverage()
        isaac_step_timing = RunningAverage()

        while sim_app.is_running() and not receiver.quit_requested:
            loop_start = time.monotonic()
            dt = max(0.0, min(loop_start - last_time, 0.1))
            last_time = loop_start

            receiver.poll(loop_start)
            state = receiver.active_state(loop_start)
            multiplier = _speed_multiplier(
                state,
                float(control_config["lt_multiplier"]),
                float(control_config["rt_multiplier"]),
            )

            forward_axis = -state.ly if bool(control_config["sdl_left_y"]) else state.ly
            strafe_axis = -state.lx if bool(control_config["invert_strafe"]) else state.lx
            if bool(control_config["lb_up"]):
                vertical_axis = float(state.lb) - float(state.rb)
            else:
                vertical_axis = float(state.rb) - float(state.lb)
            yaw_axis = state.rx if bool(control_config["invert_yaw"]) else -state.rx

            action = CameraAction(
                forward=forward_axis * float(control_config["move_speed"]) * multiplier * dt,
                strafe=strafe_axis * float(control_config["strafe_speed"]) * multiplier * dt,
                vertical=vertical_axis * float(control_config["vertical_speed"]) * multiplier * dt,
                yaw=yaw_axis * float(control_config["yaw_speed_deg"]) * multiplier * dt,
                enable_collision=bool(collision_config["enabled"]),
                collision_radius=float(collision_config["radius_m"]),
                collision_skin=float(collision_config["skin_m"]),
            )
            if any(
                abs(value) > 1e-9
                for value in (action.forward, action.strafe, action.vertical, action.yaw)
            ):
                apply_camera_action(pose, action)
                push_camera_pose(camera, pose)
                if lidar is not None:
                    lidar.set_camera_pose(pose)

            isaac_step_start = time.monotonic()
            world.step(render=render_step)
            isaac_step_timing.add(time.monotonic() - isaac_step_start)
            lidar_scan = lidar.get_lidar_data() if lidar is not None else None
            if lidar_scan is not None and lidar_viz_enabled and lidar_viewer is not None:
                try:
                    lidar_image = render_lidar_scan_opencv(
                        lidar_scan,
                        config=lidar_viz_config,
                        max_range_m=lidar.config.max_range_m,
                    )
                    sent = lidar_viewer.send(lidar_image)
                except Exception as exc:
                    lidar_viz_enabled = False
                    print(f"[viewer] OpenCV LiDAR visualization disabled: {exc}")
                else:
                    if not sent:
                        lidar_viz_enabled = False
                        print("[viewer] OpenCV LiDAR visualization process stopped")
                    if lidar_viewer.closed_by_user:
                        receiver.quit_requested = True

            ground_update = update_camera_z_from_ground_probe(pose, height_probe_config)
            if ground_update.applied:
                push_camera_pose(camera, pose)
                if lidar is not None:
                    lidar.set_camera_pose(pose)

            loop_timing.add(time.monotonic() - loop_start)
            if float(viewer_config["print_every"]) > 0.0 and loop_start - last_print >= float(viewer_config["print_every"]):
                status = "connected" if receiver.connected else "waiting"
                peer = f"{receiver.peer[0]}:{receiver.peer[1]}" if receiver.peer else "-"
                pos, rot = pose.get_pos_rot()
                lidar_summary = lidar_scan.summary() if lidar_scan is not None else {}
                print(
                    "[viewer] "
                    f"{status} peer={peer} mult={multiplier:.2f} "
                    f"pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) yaw={rot[2]:.1f} "
                    f"lidar_ranges={int(lidar_summary.get('range_count') or 0)} "
                    f"lidar_points={int(lidar_summary.get('point_count') or 0)} "
                    f"lidar_depth={int(lidar_summary.get('depth_count') or 0)} "
                    f"lidar_azimuth={int(lidar_summary.get('azimuth_count') or 0)} "
                    f"lidar_ticked_cols={int(lidar_summary.get('num_cols_in_last_step') or 0)} "
                    f"lidar_src={lidar_summary.get('source') or '-'} "
                    f"ground_m={_format_optional_m(ground_update.distance_m)} "
                    f"ray_hit={ground_update.hit_path or '-'} "
                    f"z_corr_m={ground_update.correction_m:.3f} "
                    f"avg_loop_ms={loop_timing.mean_ms:.2f} "
                    f"avg_isaac_step_ms={isaac_step_timing.mean_ms:.2f}"
                )
                if lidar_scan is not None:
                    print(_format_lidar_raw_debug(lidar_scan))
                last_print = loop_start

            sleep_s = target_dt - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        if lidar_viewer is not None:
            lidar_viewer.close()
        receiver.close()
        if sim_app is not None:
            sim_app.close()

    return 0


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        print("\nStopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
