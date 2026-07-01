"""Skill router: choose workflow and skill based on state."""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.types import LocationState, WorkflowPhase
from i2o2i_nav.coordinator.memory import LongHorizonMemory


class SkillRouter:
    """Rule-based router."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.default_plan = config.get("workflow_plan", ["exit_nav", "outdoor_route"])
        self.workflow_to_skill = {
            "floor_transition": config.get("floor_transition_skill", "uninavid"),
            "exit_nav": config.get("exit_nav_skill", "uninavid"),
            "outdoor_route": config.get("outdoor_route_skill", "socialnav"),
            "entrance_grounding": config.get("entrance_grounding_skill", "uninavid"),
            "post_entry_nav": config.get("post_entry_nav_skill", "uninavid"),
        }

    def select_next_workflow(
        self,
        current: WorkflowPhase,
        location_state: LocationState,
        memory: LongHorizonMemory,
    ) -> WorkflowPhase:
        """Return the workflow that should be active next.

        This is only a recommendation; TransitionVerifier authorizes the actual switch.
        """
        current_name = current.value
        if current_name in self.default_plan:
            idx = self.default_plan.index(current_name)
            if idx + 1 < len(self.default_plan):
                next_name = self.default_plan[idx + 1]
                return WorkflowPhase(next_name)
            # Last workflow in plan: signal done.
            return WorkflowPhase.DONE
        return current

    def select_skill(self, workflow: WorkflowPhase) -> Optional[str]:
        return self.workflow_to_skill.get(workflow.value)

    def is_terminal(self, workflow: WorkflowPhase) -> bool:
        return workflow == WorkflowPhase.DONE
