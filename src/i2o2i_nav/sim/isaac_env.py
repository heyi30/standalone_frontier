"""IsaacSim simulator adapter for I2O2I.

This module uses the native ``i2o2i_nav.sim.isaac.*`` implementation and
wraps it to match :class:`BaseSimulator`. It must be executed under IsaacSim's
own Python (``isaacsim_6.0.0/python.sh``).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import ControlCommand, Observation, Pose
from i2o2i_nav.sim.base import BaseSimulator
from i2o2i_nav.sim.isaac.env import (
    CameraCollisionConfig,
    CameraRig,
    HeightProbeConfig,
    IsaacSimConfig,
    IsaacSimEnv,
)

logger = get_logger("sim.isaac")


def _load_isaac_3dgs_usd_path() -> str | None:
    """Load the canonical scene USD path from ``configs/sim/isaac_3dgs.yaml``.

    Returns ``None`` if the file or ``usd_path`` key is missing.
    """
    try:
        project_root = Path(__file__).resolve().parents[4]
        cfg_path = project_root / "configs" / "sim" / "isaac_3dgs.yaml"
        if not cfg_path.is_file():
            return None
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        usd_path = data.get("usd_path")
        return str(usd_path) if usd_path else None
    except Exception as exc:
        logger.warning(f"Failed to load configs/sim/isaac_3dgs.yaml usd_path: {exc}")
        return None


class IsaacSimSimulator(BaseSimulator):
    """Wrap native IsaacSimEnv as an I2O2I BaseSimulator."""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)
        canonical_usd = _load_isaac_3dgs_usd_path()
        if canonical_usd:
            task_usd = self.config.get("usd_path")
            if task_usd and task_usd != canonical_usd:
                logger.info(
                    f"Overriding task usd_path '{task_usd}' with canonical "
                    f"configs/sim/isaac_3dgs.yaml usd_path '{canonical_usd}'"
                )
            self.config["usd_path"] = canonical_usd
        self._env: Optional[IsaacSimEnv] = None
        self._episode_cfg: Optional[Dict[str, Any]] = None
        self._step = 0
        self._closed = False
        self._domain_hint = config.get("domain_hint", "outdoor")
        self._building_hint = config.get("building_hint", "unknown")
        self._floor_hint = config.get("floor_hint", "outdoor")
        self._place_hint = config.get("place_hint", "sidewalk")

    # ── BaseSimulator API ────────────────────────────────────────────────

    def reset(self, episode_config: Dict[str, Any]) -> Observation:
        camera_cfg = CameraRig(
            front_yaw_deg=float(self.config.get("camera", {}).get("front_yaw_deg", 0.0)),
            back_yaw_deg=float(self.config.get("camera", {}).get("back_yaw_deg", 180.0)),
            left_yaw_deg=float(self.config.get("camera", {}).get("left_yaw_deg", 90.0)),
            right_yaw_deg=float(self.config.get("camera", {}).get("right_yaw_deg", -90.0)),
            pitch_deg=float(self.config.get("camera", {}).get("pitch_deg", 0.0)),
            height_m=float(self.config.get("camera", {}).get("height_m", 1.5)),
            width=int(self.config.get("camera", {}).get("width", 640)),
            height=int(self.config.get("camera", {}).get("height", 480)),
            hfov_deg=int(self.config.get("camera", {}).get("hfov_deg", 90)),
            single_view=bool(self.config.get("camera", {}).get("single_view", True)),
        )

        def _collision_cfg() -> CameraCollisionConfig:
            cfg = self.config.get("camera", {}).get("collision", {})
            # Collision avoidance is enabled by default; set enabled=false to disable.
            return CameraCollisionConfig(
                enabled=bool(cfg.get("enabled", True)),
                radius_m=float(cfg.get("radius_m", 0.025)),
                skin_m=float(cfg.get("skin_m", 0.005)),
            )

        def _height_probe_cfg() -> HeightProbeConfig:
            cfg = self.config.get("udp_gamepad_camera", {}).get("height_probe", {})
            # Ground-probe height keeping is enabled by default; set enabled=false to disable.
            return HeightProbeConfig(
                enabled=bool(cfg.get("enabled", True)),
                mount_offset_m=float(cfg.get("mount_offset_m", 0.2)),
                target_height_m=float(cfg.get("target_height_m", 1.0)),
                deadzone_m=float(cfg.get("deadzone_m", 0.05)),
                correction_ratio=float(cfg.get("correction_ratio", 0.1)),
                max_range_m=float(cfg.get("max_range_m", 10.0)),
            )

        isaac_cfg = IsaacSimConfig(
            usd_path=self.config.get("usd_path", ""),
            headless=bool(self.config.get("headless", True)),
            physics_dt=float(self.config.get("physics_dt", 0.005)),
            rendering_dt=float(self.config.get("rendering_dt", 0.02)),
            gpu_id=int(self.config.get("gpu_id", 0)),
            controller_hz=float(self.config.get("controller_hz", 10.0)),
            controller_dt=float(self.config.get("controller_dt", 0.1)),
            max_linear_speed=float(self.config.get("max_linear_speed", 2.0)),
            max_angular_speed=float(self.config.get("max_angular_speed", 1.5)),
            lookahead_gain=float(self.config.get("lookahead_gain", 1.0)),
            enable_lidar=bool(self.config.get("enable_lidar", False)),
            warmup_steps=int(self.config.get("warmup_steps", 5)),
            camera_rig=camera_cfg,
            collision=_collision_cfg(),
            height_probe=_height_probe_cfg(),
        )
        self._env = IsaacSimEnv(isaac_cfg)

        start_pose = episode_config.get("start_pose", {})
        z_default = camera_cfg.height_m
        episode_spec = {
            "instruction": episode_config.get("instruction", ""),
            "env_kind": self.config.get("env_kind", "outdoor"),
            "start_pose": {
                "x": float(start_pose.get("x", 0.0)),
                "y": float(start_pose.get("y", 0.0)),
                "z": float(start_pose.get("z", z_default)),
                "yaw": float(start_pose.get("yaw", 0.0)),
            },
            "goal_description": episode_config.get("goal_description"),
            "goal_xyz": np.array(episode_config.get("goal_xyz", [0.0, 0.0, z_default]), dtype=np.float32)
            if episode_config.get("goal_xyz") is not None
            else None,
            "usd_path": self.config.get("usd_path"),
        }
        self._episode_cfg = episode_config
        self._goal_xyz = episode_config.get("goal_xyz")
        self._step = 0
        obs = self._env.reset(episode_spec)
        obs.step = self._step
        return obs

    def step(self, command: ControlCommand) -> Observation:
        if self._env is None:
            raise RuntimeError("Simulator not reset")
        self._step += 1
        obs = self._env.step(command)
        obs.step = self._step
        return obs

    def get_observation(self) -> Observation:
        if self._env is None:
            raise RuntimeError("Simulator not reset")
        obs = self._env.get_observation()
        obs.step = self._step
        return obs

    def get_pose(self) -> Pose:
        obs = self.get_observation()
        return obs.pose

    def get_lidar_data(self):
        if self._env is None:
            return None
        return self._env.get_lidar_data()

    def enable_lidar(self) -> None:
        self.config["enable_lidar"] = True
        if self._env is not None:
            self._env.enable_lidar()

    def disable_lidar(self) -> None:
        self.config["enable_lidar"] = False
        if self._env is not None:
            self._env.disable_lidar()

    def check_collision(self, pose: Optional[Pose] = None) -> bool:
        return False

    def is_navigable(self, pose: Optional[Pose] = None) -> bool:
        return True

    def query_region(self, pose: Optional[Pose] = None) -> Dict[str, Any]:
        return {
            "name": self._place_hint,
            "domain": self._domain_hint,
            "building": self._building_hint,
            "floor": self._floor_hint,
            "place": self._place_hint,
        }

    def distance_to_goal(self, goal_name: str) -> float:
        if self._goal_xyz is None:
            return float("inf")
        pose = self.get_pose()
        goal = self._goal_xyz
        return __import__("math").hypot(pose.x - float(goal[0]), pose.y - float(goal[1]))

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
        self._closed = True

    @property
    def is_running(self) -> bool:
        if self._env is None:
            return False
        return self._env.is_running

    @property
    def action_space(self) -> list[str]:
        return ["forward", "left", "right", "stop"]
