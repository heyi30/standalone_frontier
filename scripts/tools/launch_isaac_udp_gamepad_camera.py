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
import socket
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
class HeightLidarUpdate:
    distance_m: float | None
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


def _load_simulation_app(headless: bool, gpu_id: int) -> Any:
    try:
        from isaacsim import SimulationApp
    except ImportError:
        try:
            from omni.isaac.kit import SimulationApp  # type: ignore[no-redef]
        except ImportError as exc:
            raise SystemExit(
                "Isaac Sim Python is required. Run this with Isaac Sim's python.sh or python environment."
            ) from exc

    return SimulationApp({"headless": headless, "multi_gpu": False, "active_gpu": gpu_id})


def _make_np_array(values: list[float]) -> Any:
    import numpy as np

    return np.array(values, dtype=np.float64)


def create_ground_height_lidar(camera_prim_path: str, config: dict[str, Any]) -> Any:
    from isaacsim.sensors.physx import RotatingLidarPhysX
    from i2o2i_nav.sim.isaac.camera import euler_to_quat_wxyz

    prim_name = str(config["prim_name"]).strip("/")
    lidar = RotatingLidarPhysX(
        prim_path=f"{camera_prim_path.rstrip('/')}/{prim_name}",
        name=prim_name,
        translation=_make_np_array([0.0, 0.0, -float(config["mount_offset_m"])]),
        orientation=euler_to_quat_wxyz(0.0, 90.0, 0.0),
        rotation_frequency=float(config["rotation_hz"]),
        fov=(float(config["horizontal_fov_deg"]), float(config["vertical_fov_deg"])),
        resolution=(float(config["horizontal_resolution_deg"]), float(config["vertical_resolution_deg"])),
        valid_range=(float(config["min_range_m"]), float(config["max_range_m"])),
    )
    lidar.initialize()
    lidar.add_depth_data_to_frame()
    if bool(config["draw"]):
        lidar.enable_visualization(draw_points=True, draw_lines=True)
    return lidar


def read_lidar_distance_m(lidar: Any, max_range_m: float) -> float | None:
    import numpy as np

    depth = lidar.get_current_frame().get("depth")
    if depth is None:
        return None

    readings = np.asarray(depth, dtype=np.float64).reshape(-1)
    valid = readings[np.isfinite(readings) & (readings > 0.0) & (readings <= float(max_range_m))]
    if valid.size == 0:
        return None
    return float(valid.min())


def update_camera_z_from_lidar(pose: Any, lidar: Any, config: dict[str, Any]) -> HeightLidarUpdate:
    distance_m = read_lidar_distance_m(lidar, float(config["max_range_m"]))
    correction_m = compute_camera_z_correction(
        distance_m,
        mount_offset_m=float(config["mount_offset_m"]),
        target_height_m=float(config["target_height_m"]),
        deadzone_m=float(config["deadzone_m"]),
        correction_ratio=float(config["correction_ratio"]),
    )
    if abs(correction_m) <= 1e-9:
        return HeightLidarUpdate(distance_m=distance_m, correction_m=0.0, applied=False)

    pos, _ = pose.get_pos_rot()
    pose.set_pos(pos[0], pos[1], pos[2] + correction_m)
    return HeightLidarUpdate(distance_m=distance_m, correction_m=correction_m, applied=True)


def _format_optional_m(value: float | None) -> str:
    if value is None:
        return "nan"
    return f"{value:.3f}"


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


def run() -> int:
    sim_config = load_sim_config()
    viewer_config = sim_config["udp_gamepad_camera"]
    udp_config = viewer_config["udp"]
    control_config = viewer_config["controls"]
    height_lidar_config = viewer_config["height_lidar"]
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
    try:
        sim_app = _load_simulation_app(bool(sim_config["headless"]), int(sim_config["gpu_id"]))

        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import open_stage
        from i2o2i_nav.sim.isaac.camera import CameraAction, CameraPose, apply_camera_action

        open_stage(str(usd_path))
        world = World(
            stage_units_in_meters=1.0,
            physics_dt=float(sim_config["physics_dt"]),
            rendering_dt=float(sim_config["rendering_dt"]),
        )
        world.reset()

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
        ground_height_lidar = create_ground_height_lidar(str(viewer_config["camera_prim"]), height_lidar_config)

        for _ in range(max(0, int(sim_config["warmup_steps"]))):
            world.step(render=not bool(sim_config["headless"]))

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

            isaac_step_start = time.monotonic()
            world.step(render=not bool(sim_config["headless"]))
            isaac_step_timing.add(time.monotonic() - isaac_step_start)
            lidar_update = update_camera_z_from_lidar(pose, ground_height_lidar, height_lidar_config)
            if lidar_update.applied:
                push_camera_pose(camera, pose)

            loop_timing.add(time.monotonic() - loop_start)
            if float(viewer_config["print_every"]) > 0.0 and loop_start - last_print >= float(viewer_config["print_every"]):
                status = "connected" if receiver.connected else "waiting"
                peer = f"{receiver.peer[0]}:{receiver.peer[1]}" if receiver.peer else "-"
                pos, rot = pose.get_pos_rot()
                print(
                    "[viewer] "
                    f"{status} peer={peer} mult={multiplier:.2f} "
                    f"pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) yaw={rot[2]:.1f} "
                    f"lidar_m={_format_optional_m(lidar_update.distance_m)} "
                    f"z_corr_m={lidar_update.correction_m:.3f} "
                    f"avg_loop_ms={loop_timing.mean_ms:.2f} "
                    f"avg_isaac_step_ms={isaac_step_timing.mean_ms:.2f}"
                )
                last_print = loop_start

            sleep_s = target_dt - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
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
