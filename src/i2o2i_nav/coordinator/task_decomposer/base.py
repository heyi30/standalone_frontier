"""Base protocol for task decomposers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from i2o2i_nav.common.planning_types import GroundedGoal, TaskPlan
from i2o2i_nav.common.types import LocationState
from i2o2i_nav.coordinator.memory import LongHorizonMemory


class TaskDecomposerProtocol(ABC):
    """Abstract protocol for grounding goals and decomposing tasks."""

    @abstractmethod
    def resolve_goal(
        self,
        instruction: str,
        location_state: LocationState,
        map_context: Optional[dict] = None,
        memory: Optional[LongHorizonMemory] = None,
    ) -> GroundedGoal:
        """Ground a natural-language instruction to a semantic target."""
        raise NotImplementedError

    @abstractmethod
    def decompose(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        memory: Optional[LongHorizonMemory] = None,
    ) -> TaskPlan:
        """Create a TaskPlan from the current state and grounded goal."""
        raise NotImplementedError
