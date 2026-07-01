"""Base workflow interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.types import FailureType, LocationState, Observation, SkillRequest, WorkflowResult
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.skills.base import BaseSkill


class Workflow(ABC):
    """Abstract task-level workflow."""

    name: str = "base"

    def __init__(self, config: Dict[str, Any], skill: BaseSkill):
        self.config = config
        self.skill = skill

    @abstractmethod
    def can_enter(self, location_state: LocationState, memory: LongHorizonMemory) -> bool:
        """Check precondition."""
        raise NotImplementedError

    @abstractmethod
    def run_step(
        self,
        observation: Observation,
        location_state: LocationState,
        memory: LongHorizonMemory,
        route_progress: float = 0.0,
    ) -> WorkflowResult:
        """Execute one step of this workflow."""
        raise NotImplementedError

    @abstractmethod
    def is_completed(
        self,
        result: WorkflowResult,
        location_state: LocationState,
        observation: Optional[Observation] = None,
    ) -> bool:
        """Check completion candidate (subject to verifier)."""
        raise NotImplementedError

    def failure_type(self) -> FailureType:
        return FailureType.NONE

    def recovery_hint(self) -> str:
        return ""
