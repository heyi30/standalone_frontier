"""Native IsaacSim simulator backend for I2O2I.

This module replaces the previous dependency on ``d2d_navagent.sim.isaac.*``
and speaks I2O2I data contracts directly:

- Input: :class:`i2o2i_nav.common.types.ControlCommand`
- Output: :class:`i2o2i_nav.common.types.Observation`

Ghost-camera mode uses four D435i cameras (front / back / left / right) for
multi-view policies such as OmniNav.  Set ``camera_rig.single_view = True`` to
render only the front camera (saves GPU when only first-person input is needed, e.g.
UniNaVid).  Robot-mounted mode requires concrete robot implementations under
``robots/``; the base contract is provided but Spot/Go2W assets are not included
in this repository.

Coordinates:
- USD scene is metric, z-up, yaw in degrees for input,
  ``euler_to_quat_wxyz`` converts to quaternion.
- Internal pose uses world metric [x, y, z] and yaw in **radians**.
- Returned :class:`Observation.pose` is the 2D navigation :class:`Pose`
  (x, y, yaw); z/pitch/roll are stored in ``Observation.metadata``.

All ``omni.*`` / ``isaacsim.*`` imports remain lazy so that plain Python can
import this module without IsaacSim installed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import ControlCommand, ControlMode, Observation, Pose
from i2o2i_nav.sim.isaac.robots import RobotConfig

logger = get_logger("sim.isaac.env")


@dataclass
class CameraRig:
    """Camera rig mount parameters (D435i)."""

    front_yaw_deg: float = 0.0
    back_yaw_deg: float = 180.0
    left_yaw_deg: float = 90.0
    right_yaw_deg: float = -90.0
    pitch_deg: float = 0.0
    height_m: float = 2.0
    width: int = 640
    height: int = 480
    hfov_deg: int = 90
    single_view: bool = False  # when True, only create front camera (e.g. UniNaVid)


@dataclass
class CameraCollisionConfig:
    """Sphere-sweep collision avoidance for ghost-camera motion."""

    enabled: bool = True
    radius_m: float = 0.1
    skin_m: float = 0.005


@dataclass
class HeightProbeConfig:
    """Downward raycast height-keep for ghost-camera motion."""

    enabled: bool = True
    mount_offset_m: float = 0.2
    target_height_m: float = 1.0
    deadzone_m: float = 0.05
    correction_ratio: float = 0.1
    max_range_m: float = 10.0


@dataclass
class IsaacSimConfig:
    """Configuration for the native IsaacSim backend."""

    usd_path: str
    headless: bool = True
    physics_dt: float = 0.005
    rendering_dt: float = 0.02
    gpu_id: int = 2
    controller_hz: float = 10.0
    controller_dt: float = 0.1
    max_linear_speed: float = 2.0
    max_angular_speed: float = 1.5
    lookahead_gain: float = 1.0
    enable_lidar: bool = False
    warmup_steps: int = 5
    camera_rig: CameraRig = field(default_factory=CameraRig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    collision: CameraCollisionConfig = field(default_factory=CameraCollisionConfig)
    height_probe: HeightProbeConfig = field(default_factory=HeightProbeConfig)


@dataclass
class IsaacEpisodeConfig:
    """Episode-level config passed to :meth:`IsaacSimEnv.reset`."""

    instruction: str = ""
    env_kind: str = "outdoor"
    start_pose: Optional[Dict[str, float]] = None
    goal_description: Optional[str] = None
    goal_xyz: Optional[np.ndarray] = None
    usd_path: Optional[str] = None


class IsaacSimEnv:
    """Native IsaacSim environment for I2O2I."""

    def __init__(self, config: IsaacSimConfig):
        self.config = config
        self._simulator_kind = "isaac_sim"
        self._kind = "outdoor"  # legacy compatibility
        self._env = None  # IsaacSimApp
        self._camera = None  # front camera (robot mode or front view)
        self._cameras: Dict[str, Any] = {}  # ghost cameras: front/back/left/right
        self._pose_state = None  # isaac.camera.CameraPose
        self._robot = None  # isaac.robots.base.IsaacRobot
        self._lidar = None  # isaac.lidar.CameraBoundRaycastLidar

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, episode_config: Dict[str, Any]) -> Observation:
        """Reset the simulator and return the first observation."""
        spec = IsaacEpisodeConfig(**episode_config)
        self._ensure_env(spec)

        start_pose = spec.start_pose or {}
        start_xyz = [
            float(start_pose.get("x", 0.0)),
            float(start_pose.get("y", 0.0)),
            float(start_pose.get("z", self.config.camera_rig.height_m)),
        ]
        start_yaw_deg = float(np.degrees(float(start_pose.get("yaw", 0.0))))
        start_rot_rpy = [0.0, self.config.camera_rig.pitch_deg, start_yaw_deg]

        if self.config.robot.enabled:
            self._ensure_robot(start_xyz, start_yaw_deg)
            self._robot.reset_pose(start_xyz, start_yaw_deg)
        else:
            self._ensure_camera(start_xyz, start_rot_rpy)
            self._pose_state.set_pose(
                start_xyz[0],
                start_xyz[1],
                start_xyz[2],
                0.0,
                self.config.camera_rig.pitch_deg,
                start_yaw_deg,
            )
            self._push_pose_to_camera()

        self._ensure_lidar()

        for _ in range(self.config.warmup_steps):
            self._env.step()

        if self.config.height_probe.enabled:
            self._apply_height_probe()

        return self.get_observation()

    def step(self, command: ControlCommand) -> Observation:
        """Apply one control command and return the next observation."""
        env = self._ensure_env()
        dt = float(self.config.controller_dt) if self.config.controller_dt else 1.0 / self.config.controller_hz

        if command.mode == ControlMode.STOP or command.stop:
            v = 0.0
            omega = 0.0
        elif command.mode == ControlMode.VELOCITY:
            v = float(command.v)
            omega = float(command.w)
        elif command.mode == ControlMode.WAYPOINT and command.target_pose is not None:
            v, omega = self._waypoint_to_velocity(command.target_pose)
        else:
            v = 0.0
            omega = 0.0

        if self.config.robot.enabled:
            self._robot.set_command(ControlCommand(mode=ControlMode.VELOCITY, v=v, w=omega))
            env.step_for(dt)
        else:
            forward_m = float(v * dt)
            yaw_deg = float(np.degrees(omega * dt))
            from i2o2i_nav.sim.isaac.camera import CameraAction, apply_camera_action

            action = CameraAction(
                forward=forward_m,
                yaw=yaw_deg,
                enable_collision=self.config.collision.enabled,
                collision_radius=self.config.collision.radius_m,
                collision_skin=self.config.collision.skin_m,
            )
            apply_camera_action(self._pose_state, action)
            self._push_pose_to_camera()
            env.step()
            if self.config.height_probe.enabled:
                self._apply_height_probe()

        return self.get_observation()

    def get_observation(self) -> Observation:
        """Capture current RGB image(s) and pose."""
        rgb_views: Dict[str, np.ndarray] = {}
        if self.config.robot.enabled:
            rgb_front = self._read_camera(self._camera)
            # Robot-mounted mode has one physical camera in the current asset.
            rgb_views = {
                "front": rgb_front,
                "back": rgb_front.copy(),
                "left": rgb_front.copy(),
                "right": rgb_front.copy(),
            }
        elif self.config.camera_rig.single_view:
            rgb_front = self._read_camera(self._cameras.get("front"))
            rgb_views = {"front": rgb_front}
        else:
            rgb_front = self._read_camera(self._cameras.get("front"))
            rgb_views = {
                "front": rgb_front,
                "back": self._read_camera(self._cameras.get("back")),
                "left": self._read_camera(self._cameras.get("left")),
                "right": self._read_camera(self._cameras.get("right")),
            }

        pose, pose_metadata = self._read_pose()
        lidar_metadata = self._read_lidar_summary()
        depth_front = self._read_depth(self._camera)
        depth_metadata = self._depth_metadata(depth_front)
        return Observation(
            rgb_front=rgb_front,
            pose=pose,
            step=getattr(self, "_step", 0),
            timestamp=time.time(),
            metadata={
                "simulator_kind": "isaac_sim",
                "rgb_views": rgb_views,
                "lidar": lidar_metadata,
                "depth_front": depth_front,
                "depth": depth_metadata,
                **pose_metadata,
            },
        )

    def get_pose(self) -> Pose:
        """Return the current 2D navigation pose."""
        return self.get_observation().pose

    def close(self) -> None:
        if self._lidar is not None:
            self._lidar.disable()
            self._lidar = None
        if self._env is not None:
            self._env.close()
            self._env = None

    @property
    def is_running(self) -> bool:
        if self._env is None:
            return False
        return self._env.is_running

    @property
    def controller_hz(self) -> float:
        return self.config.controller_hz

    def get_lidar_data(self):
        if self._lidar is None:
            return None
        return self._lidar.get_lidar_data()

    def enable_lidar(self) -> None:
        self.config.enable_lidar = True
        self._ensure_lidar()
        if self._lidar is not None:
            self._lidar.enable()

    def disable_lidar(self) -> None:
        if self._lidar is not None:
            self._lidar.disable()

    # ------------------------------------------------------------------
    # Lazy imports / wiring
    # ------------------------------------------------------------------

    def _ensure_env(self, spec: Optional[IsaacEpisodeConfig] = None):
        if self._env is not None:
            return self._env
        from i2o2i_nav.sim.isaac.app import IsaacSimApp

        usd = (spec.usd_path if spec is not None and spec.usd_path else self.config.usd_path)
        self._env = IsaacSimApp(
            usd_path=usd,
            headless=self.config.headless,
            physics_dt=(
                self.config.robot.physics_dt if self.config.robot.enabled else self.config.physics_dt
            ),
            rendering_dt=self.config.rendering_dt,
            gpu_id=self.config.gpu_id,
            auto_reset=not self.config.robot.enabled,
        )
        return self._env

    def _ensure_robot(self, start_pos, start_yaw_deg: float) -> None:
        if self._robot is not None:
            return

        from i2o2i_nav.sim.isaac.camera import create_mounted_d435i_camera

        kind = self.config.robot.kind
        if kind == "spot":
            from i2o2i_nav.sim.isaac.robots.spot import SpotRobot

            self._robot = SpotRobot(self.config.robot, start_pos, start_yaw_deg)
        elif kind == "go2w":
            from i2o2i_nav.sim.isaac.robots.go2w import Go2WRobot

            self._robot = Go2WRobot(self.config.robot, start_pos, start_yaw_deg)
        else:
            raise ValueError(f"Unsupported Isaac robot kind: {kind}")

        self._robot.spawn()

        camera_cfg = self.config.robot.camera
        camera_path = (
            f"{self.config.robot.prim_path.rstrip('/')}/"
            f"{camera_cfg.relative_prim_path.strip('/')}"
        )
        self._camera = create_mounted_d435i_camera(
            prim_path=camera_path,
            translation=camera_cfg.translation,
            orientation_wxyz=camera_cfg.orientation_wxyz,
            resolution=camera_cfg.resolution,
            frequency=camera_cfg.frequency,
            camera_axes=camera_cfg.camera_axes,
            headless=self.config.headless,
        )

        self._env.reset()
        self._camera.initialize()
        from i2o2i_nav.sim.isaac.camera import enable_camera_depth

        enable_camera_depth(self._camera)
        self._env.play()
        self._robot.initialize(self._env.world, self._env.app)
        self._env.add_physics_callback("i2o2i_robot_policy", self._robot.on_physics_step)

    def _ensure_lidar(self) -> None:
        if not self.config.enable_lidar or self._lidar is not None:
            return
        if self._camera is None or self._env is None:
            return

        from i2o2i_nav.sim.isaac.lidar import CameraBoundRaycastLidar

        camera_path = self._camera_prim_path()
        self._lidar = CameraBoundRaycastLidar.from_config_file()
        camera_position = None
        camera_yaw_deg = 0.0
        if self._pose_state is not None:
            camera_position, camera_rotation = self._pose_state.get_pos_rot()
            camera_yaw_deg = float(camera_rotation[2])
        self._lidar.create(
            camera_path,
            world=self._env.world,
            camera_position=camera_position,
            camera_yaw_deg=camera_yaw_deg,
        )

    def _ensure_camera(self, start_pos, start_rot_rpy) -> None:
        """Lazy creation on first reset."""
        if self._cameras:
            return
        from i2o2i_nav.sim.isaac.camera import CameraPose, create_d435i_camera

        rig = self.config.camera_rig
        base_roll, base_pitch, base_yaw = start_rot_rpy

        if rig.single_view:
            view_yaws = {"front": base_yaw + rig.front_yaw_deg}
        else:
            view_yaws = {
                "front": base_yaw + rig.front_yaw_deg,
                "back": base_yaw + rig.back_yaw_deg,
                "left": base_yaw + rig.left_yaw_deg,
                "right": base_yaw + rig.right_yaw_deg,
            }
        for view_name, yaw_deg in view_yaws.items():
            self._cameras[view_name] = create_d435i_camera(
                camera_pos=start_pos,
                camera_rot=[base_roll, base_pitch, yaw_deg],
                headless=self.config.headless,
                prim_path=f"/World/D435i_Camera_{view_name}",
                hfov_deg=rig.hfov_deg,
                bind_viewport=(view_name == "front"),
            )
        self._camera = self._cameras["front"]
        self._pose_state = CameraPose(start_pos, start_rot_rpy)
        if rig.single_view:
            logger.info("Ghost single-view camera enabled: front only")
        else:
            logger.info(
                "Ghost four-view cameras enabled: "
                f"front={rig.front_yaw_deg:+.1f}deg, "
                f"back={rig.back_yaw_deg:+.1f}deg, "
                f"left={rig.left_yaw_deg:+.1f}deg, "
                f"right={rig.right_yaw_deg:+.1f}deg"
            )

    # ------------------------------------------------------------------
    # Per-tick helpers
    # ------------------------------------------------------------------

    def _waypoint_to_velocity(self, target: Pose) -> tuple[float, float]:
        """Approximate a world-frame waypoint with local v/omega."""
        current = self.get_pose()
        dx = target.x - current.x
        dy = target.y - current.y
        cos_yaw = math.cos(current.yaw)
        sin_yaw = math.sin(current.yaw)
        forward = dx * cos_yaw + dy * sin_yaw
        left = -dx * sin_yaw + dy * cos_yaw
        dist = math.hypot(forward, left)
        angle = math.atan2(left, forward)
        max_v = float(self.config.max_linear_speed)
        max_w = float(self.config.max_angular_speed)
        lookahead_gain = float(self.config.lookahead_gain)
        v = min(max_v, dist * lookahead_gain)
        omega = max(-max_w, min(max_w, 2.0 * angle))
        return v, omega

    def _push_pose_to_camera(self) -> None:
        pos, _quat, dirty = self._pose_state.consume_if_dirty()
        if not dirty:
            return
        if self.config.robot.enabled:
            return
        if self._cameras:
            from i2o2i_nav.sim.isaac.camera import euler_to_quat_wxyz

            _pos, rot = self._pose_state.get_pos_rot()
            roll, pitch, yaw = rot
            rig = self.config.camera_rig
            if rig.single_view:
                view_yaws = {"front": yaw + rig.front_yaw_deg}
            else:
                view_yaws = {
                    "front": yaw + rig.front_yaw_deg,
                    "back": yaw + rig.back_yaw_deg,
                    "left": yaw + rig.left_yaw_deg,
                    "right": yaw + rig.right_yaw_deg,
                }
            for view_name, camera in self._cameras.items():
                quat = euler_to_quat_wxyz(roll, pitch, view_yaws[view_name])
                camera.set_world_pose(position=pos, orientation=quat)
        elif self._camera is not None:
            self._camera.set_world_pose(position=pos, orientation=_quat)

        if self._lidar is not None:
            self._lidar.set_camera_pose(self._pose_state)

    def _apply_height_probe(self) -> None:
        """Keep the ghost camera at the configured height above ground."""
        from i2o2i_nav.sim.isaac.ground_probe import update_camera_z_from_ground_probe

        update_result = update_camera_z_from_ground_probe(
            self._pose_state,
            {
                "mount_offset_m": self.config.height_probe.mount_offset_m,
                "target_height_m": self.config.height_probe.target_height_m,
                "deadzone_m": self.config.height_probe.deadzone_m,
                "correction_ratio": self.config.height_probe.correction_ratio,
                "max_range_m": self.config.height_probe.max_range_m,
            },
        )
        if update_result.applied:
            self._push_pose_to_camera()

    def _read_camera(self, camera) -> np.ndarray:
        rgba = camera.get_rgba() if camera is not None else None
        if rgba is None or rgba.size == 0:
            if self.config.robot.enabled:
                w, h = self.config.robot.camera.resolution
            else:
                h = self.config.camera_rig.height
                w = self.config.camera_rig.width
            return np.zeros((h, w, 3), dtype=np.uint8)
        rgb = rgba[..., :3]
        # IsaacSim RGBA is RGB; ensure contiguous return in RGB.
        return np.ascontiguousarray(rgb)

    def _read_depth(self, camera) -> np.ndarray | None:
        from i2o2i_nav.sim.isaac.camera import read_camera_depth

        return read_camera_depth(camera)

    @staticmethod
    def _depth_metadata(depth: np.ndarray | None) -> Dict[str, Any] | None:
        if depth is None or depth.size == 0:
            return None
        finite = depth[np.isfinite(depth)]
        if finite.size == 0:
            return {"shape": list(depth.shape), "min": None, "max": None, "mean": None}
        return {
            "shape": list(depth.shape),
            "min": float(finite.min()),
            "max": float(finite.max()),
            "mean": float(finite.mean()),
        }

    def _read_pose(self) -> tuple[Pose, Dict[str, Any]]:
        if self.config.robot.enabled:
            pose = self._robot.get_pose()
            # Concrete robot implementations should return I2O2I Pose.
            # We have no z/pitch/roll metadata in robot mode here.
            return pose, {}
        pos_list, rot_list = self._pose_state.get_pos_rot()
        yaw_rad = float(np.radians(rot_list[2]))
        return (
            Pose(x=float(pos_list[0]), y=float(pos_list[1]), yaw=yaw_rad),
            {
                "z": float(pos_list[2]),
                "pitch_rad": float(np.radians(rot_list[1])),
                "roll_rad": float(np.radians(rot_list[0])),
            },
        )

    def _read_lidar_summary(self) -> Dict[str, Any]:
        if self._lidar is None:
            return {"enabled": False}
        return self._lidar.get_lidar_data().summary()

    def _camera_prim_path(self) -> str:
        prim_path = getattr(self._camera, "prim_path", None)
        if prim_path:
            return str(prim_path)
        prim = getattr(self._camera, "prim", None)
        if prim is not None:
            return str(prim.GetPath())
        raise RuntimeError("Cannot resolve Isaac camera prim path for LiDAR mounting")
