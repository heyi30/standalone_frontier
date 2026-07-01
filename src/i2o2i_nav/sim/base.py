"""Base simulator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from i2o2i_nav.common.types import ControlCommand, Observation, Pose


class BaseSimulator(ABC):
    """Abstract simulator for I2O2I episodes."""

    @abstractmethod
    def reset(self, episode_config: Dict[str, Any]) -> Observation:
        """Reset simulator for a new episode. Returns initial observation."""
        raise NotImplementedError

    @abstractmethod
    def step(self, command: ControlCommand) -> Observation:
        """Apply one control command and return the next observation."""
        raise NotImplementedError

    @abstractmethod
    def get_observation(self) -> Observation:
        """Get current observation without stepping."""
        raise NotImplementedError

    @abstractmethod
    def get_pose(self) -> Pose:
        """Current agent pose."""
        raise NotImplementedError

    @abstractmethod
    def check_collision(self, pose: Optional[Pose] = None) -> bool:
        """True if the given/current pose collides."""
        raise NotImplementedError

    @abstractmethod
    def is_navigable(self, pose: Optional[Pose] = None) -> bool:
        """True if the given/current pose is on navigable area."""
        raise NotImplementedError

    @abstractmethod
    def query_region(self, pose: Optional[Pose] = None) -> Dict[str, Any]:
        """Return region annotations at pose: domain, building, floor, place."""
        raise NotImplementedError

    @abstractmethod
    def distance_to_goal(self, goal_name: str) -> float:
        """Distance to a named goal region/POI."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def action_space(self) -> List[str]:
        raise NotImplementedError


def render_blank_front_image(
    height: int = 224,
    width: int = 224,
    color: Tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """Create a blank RGB front image for mock simulators."""
    return np.full((height, width, 3), color, dtype=np.uint8)
