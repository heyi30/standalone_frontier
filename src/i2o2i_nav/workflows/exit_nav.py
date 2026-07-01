"""ExitNav workflow."""

from __future__ import annotations

from typing import Any, Dict

from i2o2i_nav.common.types import (
    DomainState,
    FailureType,
    LocationState,
    Observation,
    SkillRequest,
    WorkflowResult,
)
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.skills.base import BaseSkill
from i2o2i_nav.workflows.base import Workflow


class ExitNavWorkflow(Workflow):
    """Navigate from indoor source building to outdoor."""

    name = "exit_nav"

    def __init__(self, config: Dict[str, Any], skill: BaseSkill):
        super().__init__(config, skill)
        self.instruction = config.get("instruction", "Find the exit and leave the building.")
        target = config.get("target_xy")
        self.target_xy = (float(target[0]), float(target[1])) if target else None

    def can_enter(self, location_state: LocationState, memory: LongHorizonMemory) -> bool:
        # Allow outdoor as well: once the agent is outside, the workflow can finish.
        return location_state.domain_state in (
            DomainState.INDOOR,
            DomainState.TRANSITION,
            DomainState.OUTDOOR,
            DomainState.UNKNOWN,
        )

    def run_step(
        self,
        observation: Observation,
        location_state: LocationState,
        memory: LongHorizonMemory,
        route_progress: float = 0.0,
    ) -> WorkflowResult:
        request = SkillRequest(
            instruction=self.instruction,
            observation=observation,
            location_state=location_state,
            target_xy=self.target_xy,
            memory_summary=memory.summarize_for_skill(),
            metadata={"workflow": self.name, "phase": "exit"},
        )
        response = self.skill.act(request)
        result = WorkflowResult(
            workflow_name=self.name,
            skill_name=self.skill.name,
            skill_request=request,
            skill_response=response,
            completion_candidate=response.stop or response.arrive_pred > 0.5,
        )
        if response.service_error:
            result.failure_type = FailureType.SERVICE_ERROR
            result.recovery_hint = "Retry skill or stop"
        return result

    def is_completed(
        self,
        result: WorkflowResult,
        location_state: LocationState,
        observation: Optional[Observation] = None,
    ) -> bool:
        # Completion is primarily determined by state evidence, not by skill stop.
        if location_state.domain_state == DomainState.OUTDOOR and location_state.confidence >= 0.5:
            return True
        if result.completion_candidate and location_state.domain_state == DomainState.OUTDOOR:
            return True
        return False

    def failure_type(self) -> FailureType:
        return FailureType.FALSE_EXIT

    def recovery_hint(self) -> str:
        return "Re-enter ExitNav, exclude rejected portal"
