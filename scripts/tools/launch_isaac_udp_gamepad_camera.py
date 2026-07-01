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

import argparse
import json
import math
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_PORT = 40600
DEFAULT_CAMERA_PRIM = "/World/XboxUdpCamera"

DEFAULT_FOCAL_LENGTH_MM = 18.14756
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
DEFAULT_CAMERA_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sim" / "camera.yaml"


def _default_usd_path() -> Path:
    script_path = Path(__file__).resolve()
    candidates = [
        # assets/scenes/tool/xbox_udp_camera_server.py
        script_path.parents[1] / "test01" / "test01.usd",
        # scripts/tools/launch_isaac_udp_gamepad_camera.py
        script_path.parents[2] / "assets" / "scenes" / "test01" / "test01.usd",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


DEFAULT_USD = _default_usd_path()


def load_camera_config() -> dict[str, Any]:
    import yaml

    with DEFAULT_CAMERA_CONFIG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0.0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def non_negative_float(value: str) -> float:
    number = float(value)
    if number < 0.0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd-path", default=str(DEFAULT_USD), help="USD scene path")
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run Isaac Sim headless. Use --no-headless to show the viewport.",
    )
    parser.add_argument("--gpu", type=int, default=2, help="Isaac Sim active GPU id")
    parser.add_argument("--physics-dt", type=positive_float, default=0.005)
    parser.add_argument("--rendering-dt", type=positive_float, default=0.02)
    parser.add_argument("--tick-hz", type=positive_float, default=60.0, help="Input/control loop rate")
    parser.add_argument("--warmup-steps", type=int, default=5)

    parser.add_argument("--bind-host", default="0.0.0.0", help="UDP bind host")
    parser.add_argument("--bind-port", type=int, default=DEFAULT_PORT, help="UDP bind port")
    parser.add_argument("--client-host", default=None, help="Optional client IP allowlist")
    parser.add_argument("--stale-timeout", type=positive_float, default=0.5, help="Seconds before stale input is zeroed")
    parser.add_argument("--deadzone", type=non_negative_float, default=0.10, help="Stick deadzone")
    parser.add_argument("--trigger-deadzone", type=non_negative_float, default=0.05, help="Trigger deadzone")

    parser.add_argument("--camera-prim", default=DEFAULT_CAMERA_PRIM, help="Camera prim path to create/control")
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--hfov-deg", type=positive_float, default=90.0)

    parser.add_argument("--start-x", type=float, default=-711.2)
    parser.add_argument("--start-y", type=float, default=473.5)
    parser.add_argument("--start-z", type=float, default=1.5)
    parser.add_argument("--start-yaw-deg", type=float, default=135.0)
    parser.add_argument("--pitch-deg", type=float, default=0.0)

    parser.add_argument("--move-speed", type=positive_float, default=2.0, help="Forward/back speed in m/s")
    parser.add_argument("--strafe-speed", type=positive_float, default=2.0, help="Left/right speed in m/s")
    parser.add_argument("--vertical-speed", type=positive_float, default=1.0, help="Up/down speed in m/s")
    parser.add_argument("--yaw-speed-deg", type=positive_float, default=120.0, help="Yaw speed in deg/s")
    parser.add_argument("--lt-multiplier", type=positive_float, default=1.0, help="Full LT speed multiplier")
    parser.add_argument("--rt-multiplier", type=positive_float, default=1.0, help="Full RT speed multiplier")
    parser.add_argument(
        "--sdl-left-y",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat ly=-1 as forward, matching pygame/SDL joystick Y.",
    )
    parser.add_argument("--invert-strafe", action="store_true", help="Flip left-stick X strafe direction")
    parser.add_argument("--invert-yaw", action="store_true", help="Flip right-stick yaw direction")
    parser.add_argument("--lb-up", action="store_true", help="Use LB for up and RB for down instead of RB up/LB down")
    parser.add_argument("--print-every", type=non_negative_float, default=1.0, help="Status print interval; 0 disables")
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    usd_path = Path(args.usd_path).expanduser().resolve()
    if not usd_path.is_file():
        raise SystemExit(f"USD file not found: {usd_path}")
    camera_config = load_camera_config()
    collision_config = camera_config["udp_gamepad_camera"]["collision"]

    receiver = UdpGamepadReceiver(
        bind_host=str(args.bind_host),
        bind_port=int(args.bind_port),
        client_host=args.client_host,
        deadzone=float(args.deadzone),
        trigger_deadzone=float(args.trigger_deadzone),
        stale_timeout=float(args.stale_timeout),
    )
    print(f"[udp] Listening on {args.bind_host}:{args.bind_port}")
    if args.client_host:
        print(f"[udp] Accepting packets only from {args.client_host}")

    sim_app = None
    try:
        sim_app = _load_simulation_app(bool(args.headless), int(args.gpu))

        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import open_stage
        from i2o2i_nav.sim.isaac.camera import CameraAction, CameraPose, apply_camera_action

        open_stage(str(usd_path))
        world = World(
            stage_units_in_meters=1.0,
            physics_dt=float(args.physics_dt),
            rendering_dt=float(args.rendering_dt),
        )
        world.reset()

        pose = CameraPose(
            [float(args.start_x), float(args.start_y), float(args.start_z)],
            [0.0, float(args.pitch_deg), float(args.start_yaw_deg)],
        )
        camera = create_camera(
            prim_path=str(args.camera_prim),
            pose=pose,
            width=int(args.camera_width),
            height=int(args.camera_height),
            hfov_deg=float(args.hfov_deg),
            headless=bool(args.headless),
        )
        push_camera_pose(camera, pose)

        for _ in range(max(0, int(args.warmup_steps))):
            world.step(render=not bool(args.headless))

        print(f"[viewer] USD: {usd_path}")
        print("[viewer] Controls: left stick move/strafe, right stick X yaw, LB down, RB up")
        if float(args.lt_multiplier) != 1.0 or float(args.rt_multiplier) != 1.0:
            print("[viewer] LT/RT speed multipliers enabled")

        target_dt = 1.0 / max(float(args.tick_hz), 1.0)
        last_time = time.monotonic()
        last_print = 0.0

        while sim_app.is_running() and not receiver.quit_requested:
            loop_start = time.monotonic()
            dt = max(0.0, min(loop_start - last_time, 0.1))
            last_time = loop_start

            receiver.poll(loop_start)
            state = receiver.active_state(loop_start)
            multiplier = _speed_multiplier(state, float(args.lt_multiplier), float(args.rt_multiplier))

            forward_axis = -state.ly if bool(args.sdl_left_y) else state.ly
            strafe_axis = -state.lx if bool(args.invert_strafe) else state.lx
            if bool(args.lb_up):
                vertical_axis = float(state.lb) - float(state.rb)
            else:
                vertical_axis = float(state.rb) - float(state.lb)
            yaw_axis = state.rx if bool(args.invert_yaw) else -state.rx

            action = CameraAction(
                forward=forward_axis * float(args.move_speed) * multiplier * dt,
                strafe=strafe_axis * float(args.strafe_speed) * multiplier * dt,
                vertical=vertical_axis * float(args.vertical_speed) * multiplier * dt,
                yaw=yaw_axis * float(args.yaw_speed_deg) * multiplier * dt,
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

            world.step(render=not bool(args.headless))

            if float(args.print_every) > 0.0 and loop_start - last_print >= float(args.print_every):
                status = "connected" if receiver.connected else "waiting"
                peer = f"{receiver.peer[0]}:{receiver.peer[1]}" if receiver.peer else "-"
                pos, rot = pose.get_pos_rot()
                print(
                    "[viewer] "
                    f"{status} peer={peer} mult={multiplier:.2f} "
                    f"pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) yaw={rot[2]:.1f}"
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
    args = parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nStopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
