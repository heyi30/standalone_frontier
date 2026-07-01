"""FloorTransition workflow: move from current floor to a target floor indoors."""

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


class FloorTransitionWorkflow(Workflow):
    """Navigate indoors from the current floor to a target floor."""

    name = "floor_transition"

    def __init__(self, config: Dict[str, Any], skill: BaseSkill):
        super().__init__(config, skill)
        self.instruction = config.get(
            "instruction",
            "Find the stairs or elevator and go to the target floor.",
        )
        self.target_floor = str(config.get("target_floor", "1F"))
        target = config.get("target_xy")
        self.target_xy = (float(target[0]), float(target[1])) if target else None

    def can_enter(self, location_state: LocationState, memory: LongHorizonMemory) -> bool:
        # The workflow remains active until we are indoors on the target floor.
        return (
            location_state.domain_state in (DomainState.INDOOR, DomainState.TRANSITION, DomainState.UNKNOWN)
            and not self.is_completed(WorkflowResult(workflow_name=self.name), location_state)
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
            metadata={"workflow": self.name, "target_floor": self.target_floor},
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
            result.recovery_hint = "Retry floor transition skill"
        return result

    def is_completed(
        self,
        result: WorkflowResult,
        location_state: LocationState,
        observation: Optional[Observation] = None,
    ) -> bool:
        if (
            location_state.domain_state == DomainState.INDOOR
            and location_state.floor_state == self.target_floor
            and location_state.confidence >= 0.5
        ):
            return True
        if result.completion_candidate and location_state.floor_state == self.target_floor:
            return True
        return False

    def failure_type(self) -> FailureType:
        return FailureType.SKILL_STUCK

    def recovery_hint(self) -> str:
        return "Re-localize and retry floor transition"
