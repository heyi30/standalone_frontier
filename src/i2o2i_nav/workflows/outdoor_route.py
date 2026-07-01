"""OutdoorRoute workflow."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from i2o2i_nav.common.types import (
    BuildingState,
    DomainState,
    FailureType,
    LocationState,
    Observation,
    SkillRequest,
    WorkflowResult,
)
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.skills.base import BaseSkill
from i2o2i_nav.skills.route_segment_provider import RouteSegmentProvider
from i2o2i_nav.workflows.base import Workflow


class OutdoorRouteWorkflow(Workflow):
    """Follow outdoor route to target building entrance."""

    name = "outdoor_route"

    def __init__(self, config: Dict[str, Any], skill: BaseSkill):
        super().__init__(config, skill)
        self.instruction = config.get("instruction", "Follow the outdoor route to the target building.")
        self.route: List[Tuple[float, float]] = [tuple(float(c) for c in node) for node in config.get("route", [])]
        self.route_provider = RouteSegmentProvider(self.route, config)

    def reset(self) -> None:
        self.route_provider.reset()

    def can_enter(self, location_state: LocationState, memory: LongHorizonMemory) -> bool:
        return location_state.domain_state in (
            DomainState.OUTDOOR,
            DomainState.TRANSITION,
            DomainState.SEMI_OUTDOOR,
        )

    def run_step(
        self,
        observation: Observation,
        location_state: LocationState,
        memory: LongHorizonMemory,
        route_progress: float = 0.0,
    ) -> WorkflowResult:
        if self.route_provider.current_index == 0:
            # Lazy initialization from first observed pose.
            self.route_provider.initialize_from_pose(observation.pose)
        self.route_provider.update_progress(observation.pose)
        target_xy = self.route_provider.current_target()
        progress = self.route_provider.progress_ratio(observation.pose)
        memory.update_route_progress(progress)

        if target_xy is None:
            return WorkflowResult(
                workflow_name=self.name,
                skill_name=self.skill.name,
                failure_type=FailureType.BLOCKED_PATH,
                recovery_hint="No route target available",
                completion_candidate=False,
            )

        request = SkillRequest(
            instruction=self.instruction,
            observation=observation,
            location_state=location_state,
            target_xy=target_xy,
            target_building=self.config.get("target_building", ""),
            memory_summary=memory.summarize_for_skill(),
            metadata={"workflow": self.name, "route_progress": progress},
        )
        response = self.skill.act(request)
        result = WorkflowResult(
            workflow_name=self.name,
            skill_name=self.skill.name,
            skill_request=request,
            skill_response=response,
            progress=progress,
            completion_candidate=response.stop or response.arrive_pred > 0.5,
        )
        if response.service_error:
            result.failure_type = FailureType.SERVICE_ERROR
        return result

    def is_completed(
        self,
        result: WorkflowResult,
        location_state: LocationState,
        observation: Optional[Observation] = None,
    ) -> bool:
        # Completed if near target building transition.
        if location_state.building_state == BuildingState.TARGET_BUILDING:
            return True
        if location_state.domain_state == DomainState.TRANSITION and location_state.building_state == BuildingState.TARGET_BUILDING:
            return True
        # Also accept skill stop near the final route target (useful for mock tests
        # where the agent may stop just outside the target-building polygon).
        if result.completion_candidate and observation is not None:
            final_target = self.route[-1] if self.route else None
            target_xy = self.config.get("target_xy") or final_target
            if target_xy:
                threshold = float(self.config.get("completion_distance", 1.0))
                dist = math.hypot(observation.pose.x - target_xy[0], observation.pose.y - target_xy[1])
                if dist <= threshold:
                    return True
        return False

    def failure_type(self) -> FailureType:
        return FailureType.BLOCKED_PATH

    def recovery_hint(self) -> str:
        return "Reroute or backtrack to last reliable route node"
