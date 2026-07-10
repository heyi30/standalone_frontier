"""Habitat-GS simulator adapter for I2O2I.

This module wraps ``habitat_sim`` as a :class:`BaseSimulator`. It must be run
inside the Habitat-GS conda environment (``szj_habitat_gs``) where
``habitat_sim`` is importable.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import ControlCommand, ControlMode, Observation, Pose
from i2o2i_nav.sim.base import BaseSimulator

logger = get_logger("sim.habitat_gs")


def _yaw_to_quat_wxyz(yaw: float) -> List[float]:
    """Convert I2O2I/Habitat yaw (radians, front=-z_hab = +x_i2o2i) to quaternion [w,x,y,z].

    In the planar navigation special case (roll=pitch=0) the yaw value is the
    same for both frames because both conventions use the world up axis as the
    rotation axis and map I2O2I +x to Habitat -z.
    """
    half = yaw / 2.0
    return [math.cos(half), 0.0, math.sin(half), 0.0]


def _quat_wxyz_to_yaw(q: List[float]) -> float:
    """Extract yaw (radians) from a quaternion [w,x,y,z].

    See :func:`_yaw_to_quat_wxyz` for why this is valid for both I2O2I and
    Habitat in the roll=pitch=0 navigation case.
    """
    w, x, y, z = q
    # yaw (rotation around y-axis)
    siny = 2.0 * (w * y - z * x)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return yaw


def _i2o2i_xyz_to_habitat(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Map I2O2I (x=front, y=left, z=up) to Habitat (x=right, y=up, z=back)."""
    return -y, z, -x


def _habitat_xyz_to_i2o2i(x_hab: float, y_hab: float, z_hab: float) -> Tuple[float, float, float]:
    """Map Habitat (x=right, y=up, z=back) to I2O2I (x=front, y=left, z=up)."""
    return -z_hab, -x_hab, y_hab


def _habitat_position_to_pose(position: List[float]) -> Pose:
    """Map Habitat [x, y, z] to I2O2I Pose(x, y, yaw=0)."""
    x_i2, y_i2, _z_i2 = _habitat_xyz_to_i2o2i(
        float(position[0]), float(position[1]), float(position[2])
    )
    return Pose(x=x_i2, y=y_i2, yaw=0.0)


def _i2o2i_pose_to_habitat(pose: Pose, height_y: float) -> Tuple[List[float], List[float]]:
    """Map I2O2I Pose to Habitat position and quaternion."""
    x_hab, y_hab, z_hab = _i2o2i_xyz_to_habitat(pose.x, pose.y, height_y)
    position = [x_hab, y_hab, z_hab]
    rotation = _yaw_to_quat_wxyz(pose.yaw)
    return position, rotation


@dataclass
class _RegionOverlay:
    name: str
    domain: str
    building: str
    floor: str
    place: str
    polygon_xy: List[Tuple[float, float]]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "_RegionOverlay":
        # Prefer the new I2O2I-style polygon_xy; fall back to legacy polygon_xz.
        if "polygon_xy" in data:
            polygon = [(float(p[0]), float(p[1])) for p in data["polygon_xy"]]
        elif "polygon_xz" in data:
            logger.warning(
                "region overlay '%s' uses deprecated polygon_xz; "
                "use polygon_xy in I2O2I coordinates (x=front, y=left)",
                data.get("name", "?"),
            )
            polygon = [(float(p[0]), float(p[1])) for p in data["polygon_xz"]]
        else:
            polygon = []
        return cls(
            name=str(data.get("name", "")),
            domain=str(data.get("domain", "unknown")),
            building=str(data.get("building", "unknown")),
            floor=str(data.get("floor", "unknown")),
            place=str(data.get("place", "unknown")),
            polygon_xy=polygon,
        )

    def contains(self, x: float, y: float) -> bool:
        """Ray-casting point-in-polygon test in I2O2I x/y plane."""
        poly = self.polygon_xy
        n = len(poly)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                inside = not inside
            j = i
        return inside


class HabitatGSSimulator(BaseSimulator):
    """Wrap Habitat-GS / habitat_sim as an I2O2I BaseSimulator."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._sim: Optional[Any] = None
        self._episode_cfg: Optional[Dict[str, Any]] = None
        self._step = 0
        self._closed = False
        self._collision_count = 0
        self._last_collided = False
        self._scene: str = "unknown"

        scene_cfg = config.get("scene", {})
        self._scene = str(scene_cfg.get("scene", "unknown"))
        self._scene_dataset = scene_cfg.get("scene_dataset_config_file", "default")
        self._navmesh_path = scene_cfg.get("navmesh_path")
        self._default_agent_navmesh = bool(scene_cfg.get("default_agent_navmesh", False))
        self._enable_physics = bool(scene_cfg.get("enable_physics", False))
        self._seed = int(scene_cfg.get("seed", 0))

        sensor_cfg = config.get("sensor", {})
        self._sensor_width = int(sensor_cfg.get("width", 640))
        self._sensor_height = int(sensor_cfg.get("height", 480))
        self._sensor_hfov = int(sensor_cfg.get("hfov", 90))
        self._color_sensor = bool(sensor_cfg.get("color_sensor", True))
        self._depth_sensor = bool(sensor_cfg.get("depth_sensor", True))
        self._semantic_sensor = bool(sensor_cfg.get("semantic_sensor", False))

        agent_cfg = config.get("agent", {})
        self._agent_id = int(agent_cfg.get("agent_id", 0))
        self._agent_height_y = float(agent_cfg.get("height_y", 0.2))
        self._snap_on_reset = bool(agent_cfg.get("snap_to_navmesh_on_reset", True))

        ctrl_cfg = config.get("control", {})
        self._discrete_control = bool(ctrl_cfg.get("discrete", True))
        self._turn_threshold = float(ctrl_cfg.get("turn_threshold_radps", 0.1))
        self._forward_action = str(ctrl_cfg.get("forward_action", "move_forward"))
        self._turn_left_action = str(ctrl_cfg.get("turn_left_action", "turn_left"))
        self._turn_right_action = str(ctrl_cfg.get("turn_right_action", "turn_right"))
        self._velocity_step_count = int(ctrl_cfg.get("velocity_step_count", 1))
        self._waypoint_max_steps = int(ctrl_cfg.get("waypoint_max_steps", 8))
        self._waypoint_goal_radius = float(ctrl_cfg.get("waypoint_goal_radius", 0.25))

        region_cfg = config.get("region_hints", {})
        self._region_hint = {
            "domain": str(region_cfg.get("domain", "unknown")),
            "building": str(region_cfg.get("building", "unknown")),
            "floor": str(region_cfg.get("floor", "unknown")),
            "place": str(region_cfg.get("place", "unknown")),
        }
        self._region_overlays: List[_RegionOverlay] = [
            _RegionOverlay.from_dict(o) for o in config.get("region_overlays", [])
        ]

    # ── BaseSimulator API ────────────────────────────────────────────────

    def reset(self, episode_config: Dict[str, Any]) -> Observation:
        import habitat_sim
        import habitat_sim.utils.settings

        self._episode_cfg = dict(episode_config)
        self._step = 0
        self._collision_count = 0
        self._last_collided = False

        settings = habitat_sim.utils.settings.default_sim_settings.copy()
        settings["scene"] = self._scene
        settings["scene_dataset_config_file"] = self._scene_dataset
        settings["default_agent_navmesh"] = self._default_agent_navmesh
        settings["enable_physics"] = self._enable_physics
        settings["seed"] = self._seed
        settings["width"] = self._sensor_width
        settings["height"] = self._sensor_height
        settings["hfov"] = self._sensor_hfov
        settings["color_sensor"] = self._color_sensor
        settings["depth_sensor"] = self._depth_sensor
        settings["semantic_sensor"] = self._semantic_sensor

        cfg = habitat_sim.utils.settings.make_cfg(settings)
        self._sim = habitat_sim.Simulator(cfg)

        self._load_navmesh_if_configured()
        self._set_agent_pose(self._episode_cfg.get("start_pose", {}), snap=self._snap_on_reset)

        return self.get_observation()

    def step(self, command: ControlCommand) -> Observation:
        if self._sim is None:
            raise RuntimeError("HabitatGSSimulator.step called before reset()")

        self._last_collided = False

        if command.mode == ControlMode.STOP or command.stop:
            obs = self._sim.get_sensor_observations()
        elif command.mode == ControlMode.WAYPOINT and command.target_pose is not None:
            self._step_toward_waypoint(command.target_pose)
            obs = self._sim.get_sensor_observations()
        elif command.mode == ControlMode.VELOCITY:
            self._apply_velocity(command.v, command.w)
            obs = self._sim.get_sensor_observations()
        else:
            obs = self._sim.get_sensor_observations()

        self._step += 1
        return self._observation_from_habitat(obs)

    def get_observation(self) -> Observation:
        if self._sim is None:
            raise RuntimeError("HabitatGSSimulator.get_observation called before reset()")
        obs = self._sim.get_sensor_observations()
        return self._observation_from_habitat(obs)

    def get_pose(self) -> Pose:
        if self._sim is None:
            raise RuntimeError("HabitatGSSimulator.get_pose called before reset()")
        agent = self._sim.get_agent(self._agent_id)
        state = agent.get_state()
        position = state.position
        rotation = state.rotation
        x_i2, y_i2, _z_i2 = _habitat_xyz_to_i2o2i(
            float(position[0]), float(position[1]), float(position[2])
        )
        yaw = _quat_wxyz_to_yaw([rotation.w, rotation.x, rotation.y, rotation.z])
        return Pose(x=x_i2, y=y_i2, yaw=yaw)

    def check_collision(self, pose: Optional[Pose] = None) -> bool:
        if self._sim is None:
            return False
        if pose is None:
            return bool(self._last_collided)
        # Habitat does not provide collision-at-arbitrary-pose cheaply.
        # Fallback: navigability check (non-navigable treated as collision).
        return not self.is_navigable(pose)

    def is_navigable(self, pose: Optional[Pose] = None) -> bool:
        if self._sim is None:
            return False
        if pose is None:
            pose = self.get_pose()
        pf = self._sim.pathfinder
        if not pf.is_loaded:
            return True
        x_hab, y_hab, z_hab = _i2o2i_xyz_to_habitat(
            float(pose.x), float(pose.y), self._agent_height_y
        )
        point = np.array([x_hab, y_hab, z_hab], dtype=np.float32)
        return bool(pf.is_navigable(point))

    def query_region(self, pose: Optional[Pose] = None) -> Dict[str, Any]:
        if pose is None:
            pose = self.get_pose()
        for overlay in self._region_overlays:
            if overlay.contains(pose.x, pose.y):  # I2O2I x/y plane
                return {
                    "domain": overlay.domain,
                    "building": overlay.building,
                    "floor": overlay.floor,
                    "place": overlay.place,
                    "region_name": overlay.name,
                }
        return dict(self._region_hint)

    def distance_to_goal(self, goal_name: str) -> float:
        if self._sim is None:
            return float("inf")

        # Try scene_metadata goals first.
        scene_meta = self.config.get("scene", {})
        goals = scene_meta.get("goals", {})
        goal = goals.get(goal_name)
        if goal is not None:
            target_pose = Pose(
                x=float(goal.get("x", 0.0)),
                y=float(goal.get("y", 0.0)),
                yaw=0.0,
            )
            return self._geodesic_distance(target_pose)

        # Fallback: Euclidean distance to current goal hint if present.
        current_goal = (self._episode_cfg or {}).get("goal_pose")
        if current_goal:
            target_pose = Pose(
                x=float(current_goal.get("x", 0.0)),
                y=float(current_goal.get("y", 0.0)),
                yaw=0.0,
            )
            return self._geodesic_distance(target_pose)
        return float("inf")

    def close(self) -> None:
        if self._sim is not None:
            try:
                self._sim.close()
            except Exception as exc:
                logger.warning("HabitatGSSimulator.close error: %s", exc)
            self._sim = None
        self._closed = True

    @property
    def action_space(self) -> List[str]:
        return [
            self._forward_action,
            self._turn_left_action,
            self._turn_right_action,
        ]

    # ── Internal helpers ─────────────────────────────────────────────────

    def _load_navmesh_if_configured(self) -> None:
        if self._sim is None:
            return
        if self._navmesh_path:
            self._sim.pathfinder.load_nav_mesh(self._navmesh_path)
        elif self._default_agent_navmesh:
            # Habitat may auto-load; nothing extra needed.
            pass

    def _set_agent_pose(self, start_pose: Dict[str, Any], snap: bool = True) -> None:
        if self._sim is None:
            return
        import habitat_sim
        import quaternion

        x = float(start_pose.get("x", 0.0))
        y = float(start_pose.get("y", 0.0))
        yaw = float(start_pose.get("yaw", 0.0))
        height_y = float(start_pose.get("z", start_pose.get("height_y", self._agent_height_y)))

        position, rotation = _i2o2i_pose_to_habitat(Pose(x, y, yaw), height_y)
        if snap and self._sim.pathfinder.is_loaded:
            snapped = self._sim.pathfinder.snap_point(
                np.array(position, dtype=np.float32)
            )
            if np.isfinite(snapped).all():
                position = [float(snapped[0]), float(height_y), float(snapped[2])]
            else:
                logger.warning(
                    "snap_point returned non-finite value for start_pose "
                    "(x=%.3f, y=%.3f, height_y=%.3f); using original position. "
                    "The position may be outside the navigable mesh.",
                    x, y, height_y,
                )

        agent = self._sim.get_agent(self._agent_id)
        agent_state = habitat_sim.AgentState()
        agent_state.position = np.array(position, dtype=np.float32)
        agent_state.rotation = quaternion.quaternion(rotation[0], rotation[1], rotation[2], rotation[3])
        agent.set_state(agent_state)

    def _apply_velocity(self, v: float, w: float) -> None:
        if self._sim is None:
            return
        turn_threshold = self._turn_threshold
        steps = max(1, self._velocity_step_count)
        actions: List[str] = []
        if abs(v) > 1e-6 and abs(w) <= turn_threshold:
            actions = [self._forward_action] * steps
        elif w > turn_threshold:
            actions = [self._turn_left_action] * steps
        elif w < -turn_threshold:
            actions = [self._turn_right_action] * steps
        for action in actions:
            self._sim.step(action)
        self._update_collision_from_last_step()

    def _step_toward_waypoint(self, target: Pose) -> None:
        if self._sim is None:
            return
        import habitat_sim

        pf = self._sim.pathfinder
        agent = self._sim.get_agent(self._agent_id)
        x_hab, y_hab, z_hab = _i2o2i_xyz_to_habitat(
            target.x, target.y, self._agent_height_y
        )
        goal_position = np.array([x_hab, y_hab, z_hab], dtype=np.float32)
        if pf.is_loaded:
            goal_position = pf.snap_point(goal_position)

        follower = self._sim.make_greedy_follower(
            agent_id=self._agent_id,
            goal_position=goal_position,
        )

        for _ in range(self._waypoint_max_steps):
            pose = self.get_pose()
            if pose.distance_to(target) <= self._waypoint_goal_radius:
                break
            next_action = follower.next_action_along()
            if next_action is None:
                break
            self._sim.step(next_action)
            self._update_collision_from_last_step()

    def _update_collision_from_last_step(self) -> None:
        if self._sim is None:
            return
        collided = getattr(self._sim, "previous_step_collided", False)
        self._last_collided = bool(collided)
        if collided:
            self._collision_count += 1

    def _geodesic_distance(self, target: Pose) -> float:
        if self._sim is None:
            return float("inf")
        pf = self._sim.pathfinder
        if not pf.is_loaded:
            return self.get_pose().distance_to(target)

        pose = self.get_pose()
        x0_hab, y0_hab, z0_hab = _i2o2i_xyz_to_habitat(
            pose.x, pose.y, self._agent_height_y
        )
        x1_hab, y1_hab, z1_hab = _i2o2i_xyz_to_habitat(
            target.x, target.y, self._agent_height_y
        )
        start = np.array([x0_hab, y0_hab, z0_hab], dtype=np.float32)
        end = np.array([x1_hab, y1_hab, z1_hab], dtype=np.float32)
        try:
            path = habitat_sim.ShortestPath()
            path.requested_start = start
            path.requested_end = end
            found = pf.find_path(path)
            if found:
                return float(path.geodesic_distance)
        except Exception as exc:
            logger.warning("geodesic_distance failed: %s", exc)
        return self.get_pose().distance_to(target)

    def _observation_from_habitat(self, obs: Dict[str, Any]) -> Observation:
        rgb = obs.get("color_sensor")
        if rgb is None:
            rgb = np.full(
                (self._sensor_height, self._sensor_width, 3),
                128,
                dtype=np.uint8,
            )
        else:
            rgb = np.asarray(rgb)
            if rgb.shape[-1] == 4:
                rgb = rgb[:, :, :3]
            if rgb.dtype != np.uint8:
                rgb = (rgb * 255).clip(0, 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb.astype(np.uint8)

        depth = obs.get("depth_sensor")
        depth_summary: Optional[Dict[str, Any]] = None
        if depth is not None:
            depth_arr = np.asarray(depth)
            depth_summary = {
                "min": float(depth_arr.min()),
                "max": float(depth_arr.max()),
                "mean": float(depth_arr.mean()),
            }

        region = self.query_region()
        agent_state = self._sim.get_agent(self._agent_id).get_state() if self._sim else None
        agent_pos_i2 = None
        if agent_state is not None:
            pos = agent_state.position
            x_i2, y_i2, z_i2 = _habitat_xyz_to_i2o2i(float(pos[0]), float(pos[1]), float(pos[2]))
            agent_pos_i2 = {"x": x_i2, "y": y_i2, "z": z_i2}

        return Observation(
            rgb_front=rgb,
            pose=self.get_pose(),
            step=self._step,
            timestamp=time.time(),
            metadata={
                "simulator_kind": "habitat_gs",
                "scene": self._scene,
                "region": region,
                "depth": depth_summary,
                "collision_count": self._collision_count,
                "last_collided": self._last_collided,
                "navmesh_loaded": bool(self._sim.pathfinder.is_loaded) if self._sim else False,
                "agent_state_i2o2i": agent_pos_i2,
                "agent_state_habitat_native": {
                    "position": agent_state.position.tolist() if agent_state else None,
                    "rotation": [
                        agent_state.rotation.w,
                        agent_state.rotation.x,
                        agent_state.rotation.y,
                        agent_state.rotation.z,
                    ]
                    if agent_state
                    else None,
                },
            },
        )
