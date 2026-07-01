"""I2O2I brain-first workflow agent."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from i2o2i_nav.agent.brain_agent import BrainAgent
from i2o2i_nav.agent.workflow_executor import WorkflowExecutor
from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import (
    CognitiveToolCall,
    CognitiveToolResult,
    ExecutiveAction,
    SubTask,
    TaskPlan,
    WorkflowStepResult,
)
from i2o2i_nav.common.types import (
    ControlCommand,
    DomainState,
    EpisodeSummary,
    FailureType,
    LocationState,
    Observation,
    SkillResponse,
    WorkflowPhase,
)
from i2o2i_nav.control.local_controller import LocalController
from i2o2i_nav.coordinator.cognitive_tools import CognitiveToolRegistry
from i2o2i_nav.coordinator.location_state import (
    LocationStateEstimatorProtocol,
    create_location_state_estimator,
)
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.coordinator.progress_monitor import ProgressMonitor
from i2o2i_nav.coordinator.recovery import RecoveryManager
from i2o2i_nav.coordinator.skill_router import SkillRouter
from i2o2i_nav.coordinator.task_decomposer import (
    TaskDecomposerProtocol,
    create_task_decomposer,
)
from i2o2i_nav.coordinator.transition_verifier import TransitionVerifier
from i2o2i_nav.recording.event_recorder import EventRecorder
from i2o2i_nav.recording.frame_recorder import FrameRecorder
from i2o2i_nav.recording.video_recorder import VideoRecorder
from i2o2i_nav.sim.base import BaseSimulator
from i2o2i_nav.sim.factory import create_simulator
from i2o2i_nav.workflows.registry import WorkflowRegistry


logger = get_logger("agent.i2o2i")


class I2O2IAgent:
    """Brain-first long-horizon agent.

    An LLM brain agent (or a deterministic fallback) drives cognitive tool calls, task
    decomposition, subtask selection and workflow execution. Workflows are
    executed by :class:`WorkflowExecutor`; low-level motion comes from VLN
    skills and the local controller.
    """

    def __init__(self, task_config: Dict[str, Any], out_dir: Path):
        self.task_config = task_config
        self.out_dir = Path(out_dir)
        self.episode_id = task_config.get("episode_id", "unknown")
        self.recorder = EventRecorder(self.out_dir, self.episode_id)
        self.frame_recorder = FrameRecorder(self.out_dir)
        self.video_recorder = VideoRecorder(self.out_dir)
        self.summary = EpisodeSummary(episode_id=self.episode_id)
        self.frame_paths: list[Path] = []

        self.sim: Optional[BaseSimulator] = None
        self.controller = LocalController(task_config.get("controller", {}))

        coord_config = task_config.get("coordinator", {})
        self.location_estimator = create_location_state_estimator(
            coord_config.get("location_state_estimator", coord_config.get("location_state", {}))
        )
        self.transition_verifier = TransitionVerifier(coord_config.get("transition_verifier", {}))
        self.memory = LongHorizonMemory()
        self.progress_monitor = ProgressMonitor(coord_config.get("progress_monitor", {}))
        self.recovery = RecoveryManager(coord_config.get("recovery", {}))
        self.router = SkillRouter(coord_config.get("skill_router", {}))

        scene_metadata = task_config.get("scene_metadata", {})
        # Fall back to task-level building hints if no explicit scene metadata.
        if not scene_metadata.get("target_building"):
            scene_metadata["target_building"] = task_config.get("target_building", "")
        if not scene_metadata.get("source_building"):
            scene_metadata["source_building"] = task_config.get("source_building", "")
        if not scene_metadata.get("buildings") and task_config.get("target_building"):
            scene_metadata["buildings"] = [task_config["target_building"]]

        skill_prefs = {
            "floor_transition": self.router.workflow_to_skill.get("floor_transition", "uninavid"),
            "exit_nav": self.router.workflow_to_skill.get("exit_nav", "uninavid"),
            "outdoor_route": self.router.workflow_to_skill.get("outdoor_route", "socialnav"),
            "entrance_grounding": self.router.workflow_to_skill.get("entrance_grounding", "uninavid"),
            "post_entry_nav": self.router.workflow_to_skill.get("post_entry_nav", "uninavid"),
        }
        self.task_decomposer = create_task_decomposer({
            "scene_metadata": scene_metadata,
            "skill_preferences": skill_prefs,
            **coord_config.get("task_decomposer", {}),
        })

        self.tool_registry = CognitiveToolRegistry(
            location_estimator=self.location_estimator,
            transition_verifier=self.transition_verifier,
            progress_monitor=self.progress_monitor,
            recovery_manager=self.recovery,
            memory=self.memory,
            task_decomposer=self.task_decomposer,
        )

        self.workflow_registry: Optional[WorkflowRegistry] = None
        self.workflow_executor: Optional[WorkflowExecutor] = None

        agent_config = task_config.get("agent")
        self.brain_agent: Optional[BrainAgent] = None
        if agent_config is not None:
            self.brain_agent = BrainAgent(agent_config)

        self.task_plan: Optional[TaskPlan] = None
        self.current_subtask: Optional[SubTask] = None
        self.active_workflow: Optional[WorkflowPhase] = None
        self._last_verdict: Optional[Dict[str, Any]] = None
        self._done: bool = False

    def setup(self) -> None:
        sim_config = self.task_config.get("sim", {"backend": "mock"})
        self.sim = create_simulator(sim_config)

        skills_config = self.task_config.get("skills", {})
        self.workflow_registry = WorkflowRegistry(self.task_config, skills_config)
        self.workflow_executor = WorkflowExecutor(self.workflow_registry, self.controller)

    def run(self, max_steps: int = 200) -> EpisodeSummary:
        if self.sim is None:
            self.setup()
        assert self.sim is not None

        episode_cfg = {
            "scene_id": self.task_config.get("scene_id", "mock_default"),
            "start_pose": self.task_config.get("start_pose", {}),
        }
        obs = self.sim.reset(episode_cfg)
        instruction = self.task_config.get("instruction", "")
        task_spec = self._safe_task_config()
        self.recorder.log_task_received(instruction, self.episode_id, task_spec)
        self.recorder.log_event("episode_start", {"task_config": task_spec})
        self._record_frame(obs)

        self.memory.reset()
        self.controller.reset()
        self.progress_monitor.reset()

        # Brain-first planning loop.
        self._run_planning_loop(obs)

        if self.task_plan is None or not self.task_plan.subtasks:
            self.recorder.log_progress_warning("planning_failed", "Could not create a task plan")
            self.summary.failure_type = FailureType.PRECONDITION_FAIL
            self._finalize_summary()
            return self.summary

        self.recorder.log_task_plan_created(self.task_plan)
        self.summary.task_plan_version = self.task_plan.version

        # Main execution loop.
        for step in range(max_steps):
            self.summary.num_steps = step + 1
            self.recorder.log_step_start(step, obs)

            obs = self._execution_step(step, obs)
            if self._done:
                break
        else:
            self.recorder.log_progress_warning("max_steps", f"Reached max_steps={max_steps}")
            self.summary.failure_type = FailureType.TIMEOUT

        self._finalize_summary()
        return self.summary

    def close(self) -> None:
        if self.workflow_registry is not None:
            self.workflow_registry.close()
        if self.sim is not None:
            self.sim.close()
        self.recorder.close()

    # ── Planning ───────────────────────────────────────────────────────────

    def _run_planning_loop(self, obs: Observation) -> None:
        """Run cognitive tools until a TaskPlan exists and a subtask is selected."""
        max_planning_iterations = 20
        for _ in range(max_planning_iterations):
            if self.task_plan is not None and self.current_subtask is not None:
                return

            action = self._request_start_action(obs)
            should_continue = self._execute_executive_action(action, obs)
            if not should_continue:
                break

            if self.task_plan is not None and self.current_subtask is None:
                self._select_next_subtask(obs)

    def _request_start_action(self, obs: Observation) -> ExecutiveAction:
        if self.brain_agent is not None and self.brain_agent.is_available():
            return self.brain_agent.start_task(
                self.task_config.get("instruction", ""),
                obs,
                self.memory,
                available_tools=self.tool_registry.list_tools(),
            )
        return self._deterministic_start(obs)

    def _deterministic_start(self, obs: Observation) -> ExecutiveAction:
        if self.task_plan is None:
            return ExecutiveAction(
                action="create_plan",
                reason="Deterministic fallback: create plan from current state",
            )
        return ExecutiveAction(
            action="start_subtask",
            selected_subtask_id=self.task_plan.subtasks[0].subtask_id,
            selected_workflow=self.task_plan.subtasks[0].workflow_phase,
            reason="Deterministic fallback: start first subtask",
        )

    # ── Execution ──────────────────────────────────────────────────────────

    def _execution_step(self, step: int, obs: Observation) -> Observation:
        assert self.workflow_executor is not None

        if self.current_subtask is None or self.current_subtask.status in ("completed", "failed"):
            if not self._select_next_subtask(obs):
                self._done = True
                self.summary.success = True
                self.summary.end_to_end_success = True
                return obs

        location_state = self._estimate_location(obs)
        self.recorder.log_location_state(location_state)

        # Run workflow step.
        step_result = self.workflow_executor.run_step(
            self.current_subtask, obs, location_state, self.memory
        )
        if step_result.skill_request is not None:
            self.recorder.log_skill_request(step_result.skill_request)
        if step_result.skill_response is not None:
            self.summary.num_skill_calls += 1
            self.summary.total_skill_latency_sec += step_result.skill_response.latency_sec
            self.recorder.log_skill_response(step_result.skill_response)

        command = step_result.control_command
        if command is None:
            command = ControlCommand.stop_cmd()
        self.recorder.log_controller_action(command)

        # Precondition failure.
        if step_result.failure_type and step_result.failure_type != "none":
            self.recorder.log_progress_warning(
                step_result.failure_type,
                step_result.recovery_hint or "workflow step failed",
            )

        # Execute in simulator.
        obs = self.sim.step(command)
        self._record_frame(obs)
        self.memory.update_last_reliable_pose(obs.pose)

        # Progress / memory updates.
        warnings = self.progress_monitor.update(step, obs, step_result.skill_response or SkillResponse(), command)
        for w in warnings:
            self.recorder.log_progress_warning(w["warning_type"], w["message"])

        # Transition verification.
        if step_result.completion_candidate:
            verdicts = self._verify_transition(step_result, location_state, obs)
            self._last_verdict = verdicts
            if verdicts["switch_verdict"].can_switch:
                self._complete_subtask(self.current_subtask, verdicts["completion_verdict"])

        # LLM brain / deterministic decision.
        action = self._request_execution_decision(obs, location_state, step_result, warnings)
        self._execute_executive_action(action, obs)

        self._update_stage_metrics(location_state)
        return obs

    def _request_execution_decision(
        self,
        obs: Observation,
        location_state: LocationState,
        step_result: WorkflowStepResult,
        warnings: List[Dict[str, Any]],
    ) -> ExecutiveAction:
        context = {
            "step": self.summary.num_steps,
            "instruction": self.task_config.get("instruction", ""),
            "observation": obs,
            "location_state": location_state,
            "task_plan": self.task_plan,
            "current_subtask": self.current_subtask,
            "active_workflow": self.active_workflow,
            "progress_warnings": warnings,
            "last_verdict": self._last_verdict,
            "completion_candidate": step_result.completion_candidate,
            "memory_summary": self.memory.summarize_for_skill(),
            "available_tools": self.tool_registry.list_tools(),
        }
        if self.brain_agent is not None and self.brain_agent.is_available():
            return self.brain_agent.decide_next(context)
        return self._deterministic_decide(context)

    def _deterministic_decide(self, context: Dict[str, Any]) -> ExecutiveAction:
        warnings = context.get("progress_warnings", [])
        for w in warnings:
            if w.get("warning_type") in ("skill_stuck", "collision", "off_navmesh"):
                return ExecutiveAction(
                    action="recover",
                    selected_workflow=self.active_workflow,
                    reason="Deterministic recovery triggered by warning",
                )
        if context.get("completion_candidate"):
            return ExecutiveAction(action="verify", selected_workflow=self.active_workflow, reason="Completion candidate")
        return ExecutiveAction(action="continue_workflow", selected_workflow=self.active_workflow, reason="Continue")

    # ── Executive action dispatch ──────────────────────────────────────────

    def _execute_executive_action(self, action: ExecutiveAction, obs: Observation) -> bool:
        self.recorder.log_agent_decision(action)

        if action.action == "stop":
            self._done = True
            return False

        if action.action == "call_tool":
            self._call_cognitive_tool(action)
            return True

        if action.action == "create_plan":
            self._create_plan(obs)
            return True

        if action.action == "start_subtask":
            self._start_subtask(action)
            return True

        if action.action == "continue_workflow":
            # Nothing to do; next loop iteration continues the current subtask.
            return True

        if action.action == "verify":
            # Verification is handled automatically after completion candidates.
            return True

        if action.action == "recover":
            self._execute_recovery(action)
            return True

        if action.action == "replan":
            self.recorder.log_replan_requested(action.reason)
            self.task_plan = None
            self.current_subtask = None
            self.active_workflow = None
            return True

        return True

    def _call_cognitive_tool(self, action: ExecutiveAction) -> None:
        call = CognitiveToolCall(tool_name=action.tool_name or "", arguments=action.arguments)
        self.recorder.log_cognitive_tool_call(call)
        result = self.tool_registry.call(call)
        self.recorder.log_cognitive_tool_result(result)

        if not result.ok:
            self.recorder.log_progress_warning("cognitive_tool_error", result.error or "unknown")
            return

        if call.tool_name == "estimate_location" and isinstance(result.output, LocationState):
            # Not stored globally; location is estimated each step.
            pass
        elif call.tool_name == "ground_goal" and hasattr(result.output, "to_dict"):
            pass
        elif call.tool_name == "decompose_task":
            self.task_plan = result.output
            self.recorder.log_task_plan_created(self.task_plan)
            self.summary.task_plan_version = self.task_plan.version
        elif call.tool_name == "update_memory":
            pass
        elif call.tool_name == "recover":
            pass

    def _create_plan(self, obs: Observation) -> None:
        from i2o2i_nav.coordinator.task_decomposer.hybrid import HybridTaskDecomposer

        location_state = self._estimate_location(obs)
        instruction = self.task_config.get("instruction", "")
        goal = self.task_decomposer.resolve_goal(instruction, location_state)
        self.task_plan = self.task_decomposer.decompose(instruction, location_state, goal, self.memory)

        if isinstance(self.task_decomposer, HybridTaskDecomposer):
            self.recorder.log_task_decomposition(
                llm_request=self.task_decomposer.last_llm_request,
                llm_response=self.task_decomposer.last_llm_response,
                validation_result=self.task_decomposer.last_validation_result,
                final_plan=self.task_plan,
                grounded_goal=goal,
            )
        self.recorder.log_task_plan_created(self.task_plan)
        self.summary.task_plan_version = self.task_plan.version

    def _start_subtask(self, action: ExecutiveAction) -> None:
        if self.task_plan is None:
            return

        subtask = None
        if action.selected_subtask_id:
            subtask = next(
                (s for s in self.task_plan.subtasks if s.subtask_id == action.selected_subtask_id),
                None,
            )
        if subtask is None:
            subtask = self.task_plan.current_subtask()
        if subtask is None:
            subtask = self._next_pending_subtask()

        if subtask is None:
            return

        # Skill mismatch tracking.
        if action.selected_skill and action.selected_skill != subtask.preferred_skill:
            self.summary.skill_mismatch_count += 1
            self.recorder.log_progress_warning(
                "skill_mismatch",
                f"Brain agent selected {action.selected_skill} but workflow default is {subtask.preferred_skill}",
            )

        self.current_subtask = subtask
        self.active_workflow = subtask.workflow_phase
        subtask.status = "active"
        self.recorder.log_subtask_started(subtask)

    def _select_next_subtask(self, obs: Observation) -> bool:
        if self.task_plan is None:
            return False
        subtask = self._next_pending_subtask()
        if subtask is None:
            return False
        self._start_subtask(ExecutiveAction(
            action="start_subtask",
            selected_subtask_id=subtask.subtask_id,
            selected_workflow=subtask.workflow_phase,
            selected_skill=subtask.preferred_skill,
            reason="Select next pending subtask",
        ))
        return True

    def _next_pending_subtask(self) -> Optional[SubTask]:
        if self.task_plan is None:
            return None
        for subtask in self.task_plan.subtasks:
            if subtask.status == "pending":
                return subtask
        return None

    def _complete_subtask(self, subtask: SubTask, verdict: Any) -> None:
        subtask.status = "completed"
        self.memory.mark_workflow_completed(subtask.workflow_phase.value)
        self.summary.completed_subtasks.append(subtask.subtask_id)
        self.recorder.log_subtask_completed(subtask, verdict)
        self.current_subtask = None
        self.active_workflow = None
        if self.workflow_executor is not None:
            self.workflow_executor.active_subtask = None

    def _verify_transition(
        self,
        step_result: WorkflowStepResult,
        location_state: LocationState,
        obs: Observation,
    ) -> Dict[str, Any]:
        assert self.current_subtask is not None
        next_subtask = self._next_pending_subtask()
        next_subtask_dict = next_subtask.to_dict() if next_subtask else None

        result = self.tool_registry.call(CognitiveToolCall(
            tool_name="verify_transition",
            arguments={
                "current_subtask": self.current_subtask.to_dict(),
                "next_subtask": next_subtask_dict,
                "observation": {"pose": obs.pose.to_dict(), "step": obs.step, "metadata": obs.metadata},
                "location_state": location_state.to_dict(),
                "skill_response": step_result.skill_response.to_dict() if step_result.skill_response else {},
            },
        ))
        if result.ok and isinstance(result.output, dict):
            completion = result.output["completion_verdict"]
            switch_verdict = result.output["switch_verdict"]
        else:
            completion = self.transition_verifier.is_subgoal_completed(
                self.current_subtask.workflow_phase, obs, location_state,
                step_result.skill_response or SkillResponse(),
            )
            next_phase = next_subtask.workflow_phase if next_subtask else WorkflowPhase.DONE
            switch_verdict = self.transition_verifier.can_switch(
                self.current_subtask.workflow_phase, next_phase, location_state, self.memory
            )
        self.recorder.log_transition_verdict(completion)
        self.recorder.log_transition_verdict(switch_verdict)
        return {"completion_verdict": completion, "switch_verdict": switch_verdict}

    def _execute_recovery(self, action: ExecutiveAction) -> None:
        location_state = LocationState()
        if self.sim is not None:
            obs = self.sim.get_observation()
            location_state = self._estimate_location(obs)
        failure_type = FailureType.SKILL_STUCK
        if action.tool_name:
            try:
                failure_type = FailureType(action.tool_name)
            except ValueError:
                pass
        command, hint = self.recovery.recover(failure_type, location_state, self.memory)
        self.summary.recovery_count += 1
        self.recorder.log_recovery_event(failure_type.value, hint, "executed")
        if self.sim is not None:
            obs = self.sim.step(command)
            self._record_frame(obs)
            self.memory.update_last_reliable_pose(obs.pose)

    def _estimate_location(self, obs: Observation) -> LocationState:
        from i2o2i_nav.coordinator.location_state.hybrid import HybridLocationStateEstimator

        phase = self.active_workflow or WorkflowPhase.EXIT_NAV
        state = self.location_estimator.estimate(obs, self.sim.query_region() if self.sim else None, phase)

        if isinstance(self.location_estimator, HybridLocationStateEstimator):
            self.recorder.log_location_estimate(
                rule_state=self.location_estimator.last_rule_state or state,
                llm_state=self.location_estimator.last_llm_state,
                final_state=state,
                source=state.evidence.get("source", "hybrid"),
            )
        else:
            self.recorder.log_location_state(state)
        return state

    def _record_frame(self, obs: Observation) -> None:
        path = self.frame_recorder.record(obs.rgb_front, obs.step)
        self.frame_paths.append(path)

    def _update_stage_metrics(self, location_state: LocationState) -> None:
        if location_state.domain_state == DomainState.OUTDOOR:
            self.summary.exit_success = True
        if location_state.building_state.value == "target_building":
            self.summary.outdoor_arrival = True

    def _finalize_summary(self) -> None:
        self.summary.trace_path = str(self.recorder.trace_path)
        self.summary.report_path = str(self.recorder.report_path)
        self.video_recorder.write_video(self.frame_paths, "video.mp4")
        self.recorder.write_summary(self.summary)
        self.recorder.write_report(self.summary)

    def _safe_task_config(self) -> Dict[str, Any]:
        from i2o2i_nav.common.utils import redact_sensitive
        return redact_sensitive({k: v for k, v in self.task_config.items() if k != "instruction"})
