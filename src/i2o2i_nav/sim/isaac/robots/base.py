"""Common contracts and configuration for IsaacSim robot adapters."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from i2o2i_nav.common.types import ControlCommand, Pose


@dataclass
class RobotMountedCameraConfig:
    """Camera mounted below a robot articulation prim."""

    relative_prim_path: str = "body/D435i_Camera"
    translation: Sequence[float] = (0.4148, 0.0, 0.105)
    orientation_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0)
    camera_axes: str = "world"
    frequency: int = 20
    resolution: Sequence[int] = (640, 480)


@dataclass
class RobotConfig:
    """Optional physical robot configuration.

    When ``enabled`` is false, :class:`IsaacSimEnv` keeps its lightweight
    kinematic camera/ghost behavior.
    """

    enabled: bool = False
    kind: str = "spot"
    prim_path: str = "/World/Spot"
    asset_root: str = "assets/robots/spot"
    spawn_position: Sequence[float] = (-722.0, 466.0, 0.8)
    spawn_yaw_deg: float = 100.0
    physics_dt: float = 0.002
    camera: RobotMountedCameraConfig = field(default_factory=RobotMountedCameraConfig)


class IsaacRobot(abc.ABC):
    """Physical robot controlled by high-level I2O2I velocity commands."""

    @abc.abstractmethod
    def spawn(self) -> None:
        ...

    @abc.abstractmethod
    def initialize(self, world, simulation_app) -> None:
        ...

    @abc.abstractmethod
    def set_command(self, command: ControlCommand) -> None:
        ...

    @abc.abstractmethod
    def on_physics_step(self, step_size: float) -> None:
        ...

    @abc.abstractmethod
    def get_pose(self) -> Pose:
        ...

    @abc.abstractmethod
    def reset_pose(self, position: Sequence[float], yaw_deg: float) -> None:
        ...

    @property
    @abc.abstractmethod
    def command_vector(self) -> np.ndarray:
        """Current body-frame ``[vx, vy, wz]`` command."""
