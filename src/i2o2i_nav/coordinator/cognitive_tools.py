"""CognitiveToolRegistry: controlled tools that Kimi can request."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import (
    CognitiveToolCall,
    CognitiveToolResult,
    GroundedGoal,
    TaskPlan,
)
from i2o2i_nav.common.types import (
    ControlCommand,
    FailureType,
    LocationState,
    Observation,
    SkillResponse,
    WorkflowPhase,
)
from i2o2i_nav.coordinator.location_state import LocationStateEstimatorProtocol
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.coordinator.progress_monitor import ProgressMonitor
from i2o2i_nav.coordinator.recovery import RecoveryManager
from i2o2i_nav.coordinator.task_decomposer import TaskDecomposerProtocol
from i2o2i_nav.coordinator.transition_verifier import TransitionVerifier


logger = get_logger("coordinator.cognitive_tools")


class CognitiveToolRegistry:
    """Registers and executes cognitive coordination tools.

    Kimi outputs a tool name and arguments; the registry executes the real
    Python function and returns a serializable result. This preserves
    determinism and keeps Kimi from directly mutating global state.
    """

    def __init__(
        self,
        location_estimator: LocationStateEstimatorProtocol,
        transition_verifier: TransitionVerifier,
        progress_monitor: ProgressMonitor,
        recovery_manager: RecoveryManager,
        memory: LongHorizonMemory,
        task_decomposer: TaskDecomposerProtocol,
    ):
        self.location_estimator = location_estimator
        self.transition_verifier = transition_verifier
        self.progress_monitor = progress_monitor
        self.recovery_manager = recovery_manager
        self.memory = memory
        self.task_decomposer = task_decomposer

        self._tools: Dict[str, Callable[..., CognitiveToolResult]] = {
            "estimate_location": self._tool_estimate_location,
            "ground_goal": self._tool_ground_goal,
            "decompose_task": self._tool_decompose_task,
            "verify_transition": self._tool_verify_transition,
            "update_memory": self._tool_update_memory,
            "detect_progress": self._tool_detect_progress,
            "recover": self._tool_recover,
        }

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def call(self, call: CognitiveToolCall) -> CognitiveToolResult:
        name = call.tool_name
        if name not in self._tools:
            return CognitiveToolResult(
                tool_name=name,
                arguments=call.arguments,
                error=f"Unknown cognitive tool: {name}. Available: {self.list_tools()}",
            )
        try:
            result = self._tools[name](**call.arguments)
            return result
        except Exception as exc:
            logger.exception(f"Cognitive tool {name} failed")
            return CognitiveToolResult(
                tool_name=name,
                arguments=call.arguments,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _tool_estimate_location(
        self,
        observation: Dict[str, Any],
        current_phase: Optional[str] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        obs = self._deserialize_observation(observation)
        phase = WorkflowPhase(current_phase) if current_phase else WorkflowPhase.EXIT_NAV
        location_state = self.location_estimator.estimate(obs, None, phase)
        return CognitiveToolResult(
            tool_name="estimate_location",
            arguments={"current_phase": current_phase},
            output=location_state,
        )

    def _tool_ground_goal(
        self,
        instruction: str,
        location_state: Dict[str, Any],
        map_context: Optional[Dict[str, Any]] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        state = LocationState.from_dict(location_state)
        goal = self.task_decomposer.resolve_goal(instruction, state, map_context)
        return CognitiveToolResult(
            tool_name="ground_goal",
            arguments={"instruction": instruction},
            output=goal,
        )

    def _tool_decompose_task(
        self,
        instruction: str,
        location_state: Dict[str, Any],
        grounded_goal: Dict[str, Any],
        memory: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        state = LocationState.from_dict(location_state)
        goal = GroundedGoal.from_dict(grounded_goal)
        plan = self.task_decomposer.decompose(instruction, state, goal)
        return CognitiveToolResult(
            tool_name="decompose_task",
            arguments={"instruction": instruction},
            output=plan,
        )

    def _tool_verify_transition(
        self,
        current_subtask: Dict[str, Any],
        next_subtask: Optional[Dict[str, Any]] = None,
        observation: Optional[Dict[str, Any]] = None,
        location_state: Optional[Dict[str, Any]] = None,
        skill_response: Optional[Dict[str, Any]] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        current_phase = WorkflowPhase(current_subtask.get("workflow_phase", "exit_nav"))
        next_phase = WorkflowPhase(next_subtask["workflow_phase"]) if next_subtask else WorkflowPhase.DONE
        obs = self._deserialize_observation(observation) if observation else Observation(
            rgb_front=_blank_image(), pose=_default_pose(), step=0
        )
        state = LocationState.from_dict(location_state) if location_state else LocationState()
        response = self._deserialize_skill_response(skill_response) if skill_response else SkillResponse()

        context: Dict[str, Any] = {}
        if next_subtask:
            target = next_subtask.get("target", {})
            if target.get("target_floor"):
                context["target_floor"] = target["target_floor"]

        completion = self.transition_verifier.is_subgoal_completed(
            current_phase, obs, state, response, context=context
        )
        switch = self.transition_verifier.can_switch(
            current_phase, next_phase, state, self.memory, context=context
        )
        return CognitiveToolResult(
            tool_name="verify_transition",
            arguments={"current_subtask": current_subtask.get("subtask_id")},
            output={
                "completion_verdict": completion,
                "switch_verdict": switch,
            },
        )

    def _tool_update_memory(
        self,
        event: str,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        evidence = evidence or {}
        if event == "mark_workflow_completed":
            self.memory.mark_workflow_completed(evidence.get("workflow_name", ""))
        elif event == "mark_failure":
            failure_type = FailureType(evidence.get("failure_type", "none"))
            self.memory.mark_failure(failure_type, evidence.get("details", {}))
        elif event == "mark_verified":
            self.memory.mark_verified(
                portal=evidence.get("portal"),
                entrance=evidence.get("entrance"),
            )
        elif event == "update_route_progress":
            self.memory.update_route_progress(float(evidence.get("progress", 0.0)))
        elif event == "update_last_reliable_pose":
            pose = evidence.get("pose", {})
            from i2o2i_nav.common.types import Pose
            self.memory.update_last_reliable_pose(Pose.from_dict(pose))
        else:
            self.memory.write_event(event, evidence)
        return CognitiveToolResult(
            tool_name="update_memory",
            arguments={"event": event, "evidence": evidence},
            output={"memory_summary": self.memory.summarize_for_skill()},
        )

    def _tool_detect_progress(
        self,
        observation: Dict[str, Any],
        skill_response: Optional[Dict[str, Any]] = None,
        command: Optional[Dict[str, Any]] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        obs = self._deserialize_observation(observation)
        response = self._deserialize_skill_response(skill_response) if skill_response else SkillResponse()
        cmd = self._deserialize_command(command) if command else ControlCommand.stop_cmd()
        # ProgressMonitor requires step index; use observation step.
        warnings = self.progress_monitor.update(obs.step, obs, response, cmd)
        return CognitiveToolResult(
            tool_name="detect_progress",
            arguments={"step": obs.step},
            output={"warnings": warnings},
        )

    def _tool_recover(
        self,
        failure_type: str,
        location_state: Dict[str, Any],
        memory: Optional[Dict[str, Any]] = None,
    ) -> CognitiveToolResult:
        state = LocationState.from_dict(location_state)
        ft = FailureType(failure_type) if failure_type else FailureType.NONE
        command, hint = self.recovery_manager.recover(ft, state, self.memory)
        return CognitiveToolResult(
            tool_name="recover",
            arguments={"failure_type": failure_type},
            output={"command": command.to_dict() if hasattr(command, "to_dict") else str(command), "hint": hint},
        )

    @staticmethod
    def _deserialize_observation(data: Dict[str, Any]) -> Observation:
        from i2o2i_nav.common.types import Observation, Pose
        return Observation(
            rgb_front=_blank_image(),
            pose=Pose.from_dict(data.get("pose", {})),
            step=int(data.get("step", 0)),
            timestamp=float(data.get("timestamp", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )

    @staticmethod
    def _deserialize_skill_response(data: Dict[str, Any]) -> SkillResponse:
        from i2o2i_nav.common.types import Pose
        waypoints = [Pose.from_dict(p) for p in data.get("waypoint_plan", [])]
        return SkillResponse(
            action_commands=list(data.get("action_commands", [])),
            action_magnitudes=list(data.get("action_magnitudes", [])),
            waypoint_plan=waypoints,
            stop=bool(data.get("stop", False)),
            arrive_pred=float(data.get("arrive_pred", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            reason=str(data.get("reason", "")),
            latency_sec=float(data.get("latency_sec", 0.0)),
            service_error=data.get("service_error"),
            raw_output=dict(data.get("raw_output", {})),
            metadata=dict(data.get("metadata", {})),
        )

    @staticmethod
    def _deserialize_command(data: Dict[str, Any]) -> ControlCommand:
        from i2o2i_nav.common.types import ControlMode, Pose
        return ControlCommand(
            mode=ControlMode(data.get("mode", "stop")),
            v=float(data.get("v", 0.0)),
            w=float(data.get("w", 0.0)),
            target_pose=Pose.from_dict(data["target_pose"]) if data.get("target_pose") else None,
            stop=bool(data.get("stop", True)),
        )


def _blank_image(height: int = 224, width: int = 224) -> Any:
    import numpy as np
    return np.zeros((height, width, 3), dtype=np.uint8)


def _default_pose() -> Any:
    from i2o2i_nav.common.types import Pose
    return Pose()
