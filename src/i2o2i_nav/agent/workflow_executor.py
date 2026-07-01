"""WorkflowExecutor: run one step of an active subtask's workflow."""

from __future__ import annotations

from typing import Any, Dict

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import SubTask, WorkflowStepResult
from i2o2i_nav.common.types import LocationState, Observation
from i2o2i_nav.control.local_controller import LocalController
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.workflows.base import Workflow
from i2o2i_nav.workflows.registry import WorkflowRegistry


logger = get_logger("agent.workflow_executor")


class WorkflowExecutor:
    """Execute workflow steps for the currently active subtask."""

    def __init__(self, registry: WorkflowRegistry, controller: LocalController):
        self.registry = registry
        self.controller = controller
        self.active_subtask: SubTask | None = None
        self.active_workflow: Workflow | None = None

    def set_subtask(self, subtask: SubTask) -> Workflow:
        """Switch the executor to a new subtask."""
        if self.active_subtask is None or self.active_subtask.subtask_id != subtask.subtask_id:
            self.controller.reset()
        self.active_subtask = subtask
        self.active_workflow = self.registry.get_or_create(subtask)
        return self.active_workflow

    def run_step(
        self,
        subtask: SubTask,
        observation: Observation,
        location_state: LocationState,
        memory: LongHorizonMemory,
    ) -> WorkflowStepResult:
        """Run one workflow step and convert the skill response to a command."""
        workflow = self.set_subtask(subtask)
        subtask.status = "active"

        if not workflow.can_enter(location_state, memory):
            return WorkflowStepResult(
                workflow_phase=subtask.workflow_phase,
                subtask_id=subtask.subtask_id,
                failure_type="precondition_fail",
                recovery_hint=f"Workflow {workflow.name} cannot enter current state",
            )

        result = workflow.run_step(observation, location_state, memory, route_progress=memory.route_progress)
        skill_response = result.skill_response
        command = self.controller.update(skill_response) if skill_response else None

        completion_candidate = False
        if workflow.is_completed(result, location_state, observation):
            completion_candidate = True

        return WorkflowStepResult(
            workflow_phase=subtask.workflow_phase,
            subtask_id=subtask.subtask_id,
            skill_request=result.skill_request,
            skill_response=skill_response,
            control_command=command,
            progress=result.progress,
            completion_candidate=completion_candidate,
            failure_type=result.failure_type.value,
            recovery_hint=result.recovery_hint,
        )
