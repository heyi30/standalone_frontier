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
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FOCAL_LENGTH_MM = 18.14756
DEFAULT_SIM_CONFIG = REPO_ROOT / "configs" / "sim" / "isaac_3dgs.yaml"
DEFAULT_CAMERA_CONFIG = REPO_ROOT / "configs" / "sim" / "camera.yaml"
DEFAULT_FRONTIER_PYTHON = REPO_ROOT / "libs" / "standalone_frontier" / "python"
DEFAULT_FRONTIER_OUTPUT = REPO_ROOT / "out" / "frontier_grid.png"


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


@dataclass
class FrontierRuntime:
    mapper: Any
    output_path: Path
    debug_output_dir: Path
    reset_each_update: bool
    image_scale: int
    width: int
    height: int
    meters_per_pixel: float
    origin_x: float
    origin_y: float
    robot_radius_m: float
    obstacle_radius_m: float
    lidar_y_positive_is_left: bool
    raw_obstacle_mask: Any | None = None
    dilated_obstacle_mask: Any | None = None
    reachable_mask: Any | None = None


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


def _resolve_output_path(value: Any) -> Path:
    if value is None:
        return DEFAULT_FRONTIER_OUTPUT
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _resolve_frontier_debug_dir(value: Any, output_path: Path) -> Path:
    if value is None:
        return output_path.parent / "frontier_debug"
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def create_frontier_runtime(config: dict[str, Any] | None) -> FrontierRuntime | None:
    config = dict(config or {})
    if not bool(config.get("enabled", False)):
        return None

    width = int(config.get("width", 1024))
    height = int(config.get("height", 1024))
    meters_per_pixel = float(config.get("meters_per_pixel", 0.1))
    origin_x = float(config.get("origin_x", 0.0))
    origin_y = float(config.get("origin_y", 0.0))
    robot_radius_m = float(config.get("robot_radius_m", 0.25))
    obstacle_radius_m = float(config.get("obstacle_radius_m", 0.15))
    lidar_y_positive_is_left = bool(config.get("lidar_y_positive_is_left", True))
    output_path = _resolve_output_path(config.get("output_path"))

    frontier_python = str(DEFAULT_FRONTIER_PYTHON)
    if frontier_python not in sys.path:
        sys.path.insert(0, frontier_python)

    from omninav_frontier import FrontierMap

    try:
        mapper = FrontierMap(
            width=width,
            height=height,
            meters_per_pixel=meters_per_pixel,
            origin_x=origin_x,
            origin_y=origin_y,
            robot_radius_m=robot_radius_m,
            obstacle_radius_m=obstacle_radius_m,
            lidar_y_positive_is_left=lidar_y_positive_is_left,
            min_frontier_distance_m=float(config.get("min_frontier_distance_m", 0.5)),
            max_frontier_distance_m=float(config.get("max_frontier_distance_m", 20.0)),
            min_boundary_length_px=int(config.get("min_boundary_length_px", 20)),
            lib_path=config.get("lib_path"),
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            "Frontier is enabled but libomninav_frontier.so was not found. "
            f"Build it first with: {REPO_ROOT / 'libs' / 'standalone_frontier' / 'scripts' / 'build.sh'}"
        ) from exc
    return FrontierRuntime(
        mapper=mapper,
        output_path=output_path,
        debug_output_dir=_resolve_frontier_debug_dir(config.get("debug_output_dir"), output_path),
        reset_each_update=bool(config.get("reset_each_update", False)),
        image_scale=max(1, int(config.get("image_scale", 1))),
        width=width,
        height=height,
        meters_per_pixel=meters_per_pixel,
        origin_x=origin_x,
        origin_y=origin_y,
        robot_radius_m=robot_radius_m,
        obstacle_radius_m=obstacle_radius_m,
        lidar_y_positive_is_left=lidar_y_positive_is_left,
    )


def _frontier_world_to_pixel(frontier: FrontierRuntime, world_x: float, world_y: float) -> tuple[int, int] | None:
    col = math.floor(((world_x - frontier.origin_x) / frontier.meters_per_pixel) + float(frontier.width) * 0.5)
    row = math.floor(((frontier.origin_y - world_y) / frontier.meters_per_pixel) + float(frontier.height) * 0.5)
    if row < 0 or row >= frontier.height or col < 0 or col >= frontier.width:
        return None
    return int(row), int(col)


def _frontier_lidar_point_to_world(frontier: FrontierRuntime, range_m: float, angle_rad: float, pose: Any) -> tuple[float, float]:
    local_forward = float(range_m) * math.cos(angle_rad)
    local_left = (1.0 if frontier.lidar_y_positive_is_left else -1.0) * float(range_m) * math.sin(angle_rad)
    yaw = math.radians(float(pose.yaw))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return (
        float(pose.x) + c * local_forward - s * local_left,
        float(pose.y) + s * local_forward + c * local_left,
    )


def _set_mask_disk(mask: Any, row: int, col: int, radius_m: float, value: int, meters_per_pixel: float) -> None:
    radius_px = max(0, int(math.ceil(float(radius_m) / float(meters_per_pixel))))
    for dr in range(-radius_px, radius_px + 1):
        for dc in range(-radius_px, radius_px + 1):
            if dr * dr + dc * dc > radius_px * radius_px:
                continue
            mask_row = row + dr
            mask_col = col + dc
            if 0 <= mask_row < mask.shape[0] and 0 <= mask_col < mask.shape[1]:
                mask[mask_row, mask_col] = value


def _reachable_component(obstacle_mask: Any, start: tuple[int, int]) -> Any:
    import numpy as np

    reachable = np.zeros_like(obstacle_mask, dtype=np.uint8)
    start_row, start_col = start
    if obstacle_mask[start_row, start_col] != 0:
        return reachable

    pending: deque[tuple[int, int]] = deque([(start_row, start_col)])
    reachable[start_row, start_col] = 1
    height, width = obstacle_mask.shape
    while pending:
        row, col = pending.popleft()
        for next_row, next_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if next_row < 0 or next_row >= height or next_col < 0 or next_col >= width:
                continue
            if reachable[next_row, next_col] != 0 or obstacle_mask[next_row, next_col] != 0:
                continue
            reachable[next_row, next_col] = 1
            pending.append((next_row, next_col))
    return reachable


def update_frontier_debug_masks(frontier: FrontierRuntime, ranges_array: Any, pose: Any, lidar_config: Any) -> None:
    import numpy as np

    if frontier.raw_obstacle_mask is None or frontier.raw_obstacle_mask.shape != (frontier.height, frontier.width):
        frontier.raw_obstacle_mask = np.zeros((frontier.height, frontier.width), dtype=np.uint8)
    if frontier.reset_each_update:
        frontier.raw_obstacle_mask.fill(0)

    range_min = float(lidar_config.min_range_m)
    range_max = float(lidar_config.max_range_m)
    angle_increment = math.radians(float(lidar_config.horizontal_fov_deg)) / float(ranges_array.size)
    for index, raw_range in enumerate(ranges_array):
        distance = float(raw_range)
        if not math.isfinite(distance) or distance < range_min or distance >= range_max:
            continue
        world_x, world_y = _frontier_lidar_point_to_world(frontier, distance, angle_increment * float(index), pose)
        pixel = _frontier_world_to_pixel(frontier, world_x, world_y)
        if pixel is None:
            continue
        frontier.raw_obstacle_mask[pixel[0], pixel[1]] = 1

    frontier.dilated_obstacle_mask = np.zeros_like(frontier.raw_obstacle_mask, dtype=np.uint8)
    raw_rows, raw_cols = np.nonzero(frontier.raw_obstacle_mask)
    for row, col in zip(raw_rows.tolist(), raw_cols.tolist()):
        _set_mask_disk(frontier.dilated_obstacle_mask, row, col, frontier.obstacle_radius_m, 1, frontier.meters_per_pixel)

    agent_pixel = _frontier_world_to_pixel(frontier, float(pose.x), float(pose.y))
    if agent_pixel is None:
        frontier.reachable_mask = np.zeros_like(frontier.raw_obstacle_mask, dtype=np.uint8)
        return
    _set_mask_disk(
        frontier.dilated_obstacle_mask,
        agent_pixel[0],
        agent_pixel[1],
        frontier.robot_radius_m,
        0,
        frontier.meters_per_pixel,
    )
    frontier.reachable_mask = _reachable_component(frontier.dilated_obstacle_mask, agent_pixel)


def update_frontier_from_scan(frontier: FrontierRuntime, scan: Any, pose: Any, lidar_config: Any) -> Any | None:
    ranges = getattr(scan, "ranges", None)
    if not getattr(scan, "enabled", False) or ranges is None:
        return None

    import numpy as np

    ranges_array = np.asarray(ranges, dtype=np.float64).reshape(-1)
    if ranges_array.size == 0:
        return None

    range_min = float(lidar_config.min_range_m)
    range_max = float(lidar_config.max_range_m)
    update_ranges = np.where(ranges_array >= range_min, ranges_array, np.inf)
    update_frontier_debug_masks(frontier, ranges_array, pose, lidar_config)
    angle_increment = math.radians(float(lidar_config.horizontal_fov_deg)) / float(ranges_array.size)
    return frontier.mapper.update(
        ranges=update_ranges,
        angle_min=0.0,
        angle_increment=angle_increment,
        range_min=range_min,
        range_max=range_max,
        odom=(float(pose.x), float(pose.y), float(pose.z), math.radians(float(pose.yaw))),
        reset=frontier.reset_each_update,
    )


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    import struct
    import zlib

    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def _write_rgb_png(image: Any, output_path: Path) -> None:
    import struct
    import zlib

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        height, width = image.shape[:2]
        raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        f.write(_png_chunk(b"IDAT", zlib.compress(raw)))
        f.write(_png_chunk(b"IEND", b""))


def save_frontier_grid_png(result: Any, output_path: Path, scale: int = 1) -> None:
    import numpy as np

    grid = np.asarray(result.grid_map, dtype=np.uint8)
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
    for frontier in result.frontiers:
        midpoint = frontier.get("midpoint_rc")
        if not midpoint or len(midpoint) != 2:
            continue
        row = int(round(float(midpoint[0])))
        col = int(round(float(midpoint[1])))
        if 0 <= row < height and 0 <= col < width:
            image[max(0, row - 2) : min(height, row + 3), max(0, col - 2) : min(width, col + 3)] = [255, 0, 0]

    if scale > 1:
        image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)

    _write_rgb_png(image, output_path)


def save_frontier_debug_masks(frontier: FrontierRuntime) -> dict[str, Path]:
    import numpy as np

    outputs = {
        "raw": frontier.debug_output_dir / "raw_obstacles.png",
        "dilated": frontier.debug_output_dir / "dilated_obstacles.png",
        "reachable": frontier.debug_output_dir / "reachable_component.png",
    }
    masks = {
        "raw": frontier.raw_obstacle_mask,
        "dilated": frontier.dilated_obstacle_mask,
        "reachable": frontier.reachable_mask,
    }
    colors = {
        "raw": np.array([255, 80, 80], dtype=np.uint8),
        "dilated": np.array([255, 170, 40], dtype=np.uint8),
        "reachable": np.array([80, 220, 120], dtype=np.uint8),
    }
    for name, mask in masks.items():
        if mask is None:
            continue
        image = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        image[np.asarray(mask, dtype=np.uint8) != 0] = colors[name]
        if frontier.image_scale > 1:
            image = np.repeat(np.repeat(image, frontier.image_scale, axis=0), frontier.image_scale, axis=1)
        _write_rgb_png(image, outputs[name])
    return outputs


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
    height_probe_config = viewer_config["height_probe"]
    frontier_config = viewer_config.get("frontier", {})
    start_pose_config = viewer_config["start_pose"]
    sim_camera_config = sim_config["camera"]

    usd_path = Path(sim_config["usd_path"]).expanduser().resolve()
    if not usd_path.is_file():
        raise SystemExit(f"USD file not found: {usd_path}")
    camera_config = load_camera_config()
    collision_config = camera_config["udp_gamepad_camera"]["collision"]
    frontier = create_frontier_runtime(frontier_config)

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
        sim_app = _load_simulation_app(
            bool(sim_config["headless"]),
            int(sim_config["gpu_id"]),
            int(sim_camera_config["width"]),
            int(sim_camera_config["height"]),
        )

        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import open_stage
        from i2o2i_nav.sim.isaac.camera import CameraAction, CameraPose, apply_camera_action
        from i2o2i_nav.sim.isaac.lidar import CameraBoundRaycastLidar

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

        lidar = CameraBoundRaycastLidar.from_config_file()
        if lidar.config.enabled:
            lidar.create(
                str(viewer_config["camera_prim"]),
                world=world,
                camera_position=[pose.x, pose.y, pose.z],
                camera_yaw_deg=pose.yaw,
            )
        else:
            lidar = None

        render_step = not bool(sim_config["headless"])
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
        if frontier is not None:
            print(f"[frontier] enabled output={frontier.output_path}")

        target_dt = 1.0 / max(float(viewer_config["tick_hz"]), 1.0)
        last_time = time.monotonic()
        last_print = 0.0
        loop_timing = RunningAverage()
        isaac_step_timing = RunningAverage()
        frontier_result = None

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

            ground_update = update_camera_z_from_ground_probe(pose, height_probe_config)
            if ground_update.applied:
                push_camera_pose(camera, pose)
                if lidar is not None:
                    lidar.set_camera_pose(pose)

            if frontier is not None and lidar is not None:
                frontier_result = update_frontier_from_scan(frontier, lidar.get_lidar_data(), pose, lidar.config)

            loop_timing.add(time.monotonic() - loop_start)
            if float(viewer_config["print_every"]) > 0.0 and loop_start - last_print >= float(viewer_config["print_every"]):
                status = "connected" if receiver.connected else "waiting"
                peer = f"{receiver.peer[0]}:{receiver.peer[1]}" if receiver.peer else "-"
                pos, rot = pose.get_pos_rot()
                print(
                    "[viewer] "
                    f"{status} peer={peer} mult={multiplier:.2f} "
                    f"pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) yaw={rot[2]:.1f} "
                    f"ground_m={_format_optional_m(ground_update.distance_m)} "
                    f"ray_hit={ground_update.hit_path or '-'} "
                    f"z_corr_m={ground_update.correction_m:.3f} "
                    f"avg_loop_ms={loop_timing.mean_ms:.2f} "
                    f"avg_isaac_step_ms={isaac_step_timing.mean_ms:.2f}"
                )
                if frontier is not None and frontier_result is not None:
                    save_frontier_grid_png(frontier_result, frontier.output_path, frontier.image_scale)
                    debug_paths = save_frontier_debug_masks(frontier)
                    print(
                        f"[frontier] grid={frontier.output_path} "
                        f"raw={debug_paths['raw']} "
                        f"dilated={debug_paths['dilated']} "
                        f"reachable={debug_paths['reachable']} "
                        f"frontiers={json.dumps(frontier_result.frontiers, ensure_ascii=False)}"
                    )
                last_print = loop_start

            sleep_s = target_dt - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        receiver.close()
        if frontier is not None:
            frontier.mapper.close()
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
