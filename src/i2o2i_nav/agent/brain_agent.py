"""Generic brain agent for I2O2I-Nav.

The brain agent is the high-level executive: it reasons over cognitive tools,
task plans, subtasks, and workflows. It is intentionally provider-agnostic;
the actual model API is selected through ``i2o2i_nav.llm.factory``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import ExecutiveAction
from i2o2i_nav.common.types import Observation, WorkflowPhase
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.llm.base import BaseLLMClient
from i2o2i_nav.llm.factory import create_llm_client


logger = get_logger("agent.brain")


class BrainAgent:
    """High-level brain that reasons over cognitive tools and plans."""

    VALID_ACTIONS = {
        "call_tool",
        "create_plan",
        "start_subtask",
        "continue_workflow",
        "verify",
        "recover",
        "replan",
        "stop",
    }

    def __init__(self, config: Dict[str, Any], client: Optional[BaseLLMClient] = None):
        self.config = config
        self.decision_every_n_steps = int(config.get("decision_every_n_steps", 1))
        self.temperature = float(config.get("temperature", 0.3))
        self.max_retries = int(config.get("max_retries", 2))
        self.allowed_tools = list(config.get("allowed_tools", [
            "estimate_location",
            "ground_goal",
            "decompose_task",
            "verify_transition",
            "update_memory",
            "detect_progress",
            "recover",
        ]))
        self.allowed_workflows = list(config.get("allowed_workflows", [
            "floor_transition",
            "exit_nav",
            "outdoor_route",
            "entrance_grounding",
            "post_entry_nav",
        ]))
        self.allowed_skills = list(config.get("allowed_skills", ["uninavid", "socialnav", "omninav", "mock"]))
        self.client = client if client is not None else self._create_client(config)

    def _create_client(self, config: Dict[str, Any]) -> BaseLLMClient:
        return create_llm_client(config)

    def is_available(self) -> bool:
        return self.client is not None and self.client.is_available()

    def start_task(
        self,
        instruction: str,
        observation: Observation,
        memory: LongHorizonMemory,
        available_tools: Optional[List[str]] = None,
    ) -> ExecutiveAction:
        """Return the first cognitive action for a new task."""
        if not self.is_available():
            return self._fallback_start(instruction, observation, memory, available_tools)

        prompt = self._build_start_prompt(instruction, observation, available_tools)
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]
        raw = self.client.chat(messages, temperature=self.temperature, json_mode=True)
        action = self._parse_action(raw)
        action.prompt_summary = prompt[:600]
        return action

    def decide_next(self, context: Dict[str, Any]) -> ExecutiveAction:
        """Return the next high-level action during task execution."""
        if not self.is_available():
            return self._fallback_decide(context)

        step = int(context.get("step", 0))
        if step % self.decision_every_n_steps != 0:
            return ExecutiveAction(action="continue_workflow", reason="skip step")

        prompt = self._build_decision_prompt(context)
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]
        raw = self.client.chat(messages, temperature=self.temperature, json_mode=True)
        current_workflow = self._get_current_workflow(context)
        action = self._parse_action(raw, current_workflow=current_workflow)
        action.prompt_summary = prompt[:600]
        return action

    def _system_prompt(self) -> str:
        return (
            "You are the executive brain of an indoor-outdoor-indoor navigation robot. "
            "You receive natural-language tasks and decide which cognitive tool, subtask, or workflow to use. "
            "You NEVER output low-level control commands (velocity, steering angle, waypoint coordinates). "
            "Low-level motion is produced by VLN skills and a local controller.\n\n"
            "Allowed cognitive tools:\n- " + "\n- ".join(self.allowed_tools) + "\n\n"
            "Allowed workflows:\n- " + "\n- ".join(self.allowed_workflows) + "\n\n"
            "Allowed skills:\n- " + "\n- ".join(self.allowed_skills) + "\n\n"
            "Rules:\n"
            "1. Start a task by estimating the location state, then grounding the goal, then decomposing the task.\n"
            "2. Only after a TaskPlan exists, select a subtask/workflow to execute.\n"
            "3. When a workflow completion candidate appears, request verify_transition before switching.\n"
            "4. If progress warnings indicate stuck/collision/off-navmesh, request recover.\n"
            "5. Do not bypass the transition verifier; switching is only a recommendation.\n"
            "6. SkillResponse.stop is a completion candidate, not a confirmed handoff.\n\n"
            "Respond with a JSON object matching this schema:\n"
            "{\n"
            '  "action": "call_tool|create_plan|start_subtask|continue_workflow|verify|recover|replan|stop",\n'
            '  "tool_name": "<name if action==call_tool>",\n'
            '  "arguments": {},\n'
            '  "selected_subtask_id": "<id if action==start_subtask>",\n'
            '  "selected_workflow": "<phase name>",\n'
            '  "selected_skill": "<skill name>",\n'
            '  "reason": "<brief rationale>"\n'
            "}"
        )

    def _build_start_prompt(
        self,
        instruction: str,
        observation: Observation,
        available_tools: Optional[List[str]] = None,
    ) -> str:
        data = {
            "task_stage": "start",
            "instruction": instruction,
            "pose": observation.pose.to_dict(),
            "step": observation.step,
            "available_tools": available_tools or self.allowed_tools,
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    def _build_decision_prompt(self, context: Dict[str, Any]) -> str:
        plan_dict = None
        task_plan = context.get("task_plan")
        if task_plan is not None and hasattr(task_plan, "to_dict"):
            plan_dict = task_plan.to_dict()

        subtask_dict = None
        current_subtask = context.get("current_subtask")
        if current_subtask is not None and hasattr(current_subtask, "to_dict"):
            subtask_dict = current_subtask.to_dict()

        location_state = context.get("location_state")
        location_dict = location_state.to_dict() if hasattr(location_state, "to_dict") else location_state

        data = {
            "task_stage": "execution",
            "step": context.get("step"),
            "instruction": context.get("instruction", ""),
            "pose": context.get("observation", {}).pose.to_dict() if isinstance(context.get("observation"), Observation) else None,
            "location_state": location_dict,
            "task_plan": plan_dict,
            "current_subtask": subtask_dict,
            "active_workflow": context.get("active_workflow"),
            "progress_warnings": context.get("progress_warnings", []),
            "last_verdict": context.get("last_verdict"),
            "completion_candidate": context.get("completion_candidate", False),
            "memory_summary": context.get("memory_summary", ""),
            "available_tools": context.get("available_tools", self.allowed_tools),
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    def _parse_action(self, raw: str, current_workflow: Optional[WorkflowPhase] = None) -> ExecutiveAction:
        for attempt in range(self.max_retries + 1):
            try:
                data = json.loads(raw) if raw else {}
                action_str = str(data.get("action", "continue_workflow")).lower()
                if action_str not in self.VALID_ACTIONS:
                    logger.warning(f"Invalid action '{action_str}'; falling back to continue_workflow")
                    action_str = "continue_workflow"

                selected_workflow = None
                wf_value = data.get("selected_workflow")
                if wf_value:
                    if wf_value in self.allowed_workflows:
                        selected_workflow = WorkflowPhase(wf_value)
                    else:
                        logger.warning(f"Disallowed workflow '{wf_value}'")

                tool_name = data.get("tool_name")
                if action_str == "call_tool" and tool_name and tool_name not in self.allowed_tools:
                    logger.warning(f"Disallowed tool '{tool_name}'; falling back to continue_workflow")
                    action_str = "continue_workflow"
                    tool_name = None

                selected_skill = data.get("selected_skill")
                if selected_skill and selected_skill not in self.allowed_skills:
                    logger.warning(f"Disallowed skill '{selected_skill}'")
                    selected_skill = None

                return ExecutiveAction(
                    action=action_str,
                    tool_name=tool_name,
                    arguments=dict(data.get("arguments", {})),
                    selected_subtask_id=data.get("selected_subtask_id"),
                    selected_workflow=selected_workflow or current_workflow,
                    selected_skill=selected_skill,
                    reason=str(data.get("reason", "")),
                    decision_json=data,
                )
            except Exception as exc:
                logger.warning(f"Failed to parse executive action (attempt {attempt + 1}): {exc}; raw={raw[:200]}")
                raw = "{}"
        return ExecutiveAction(
            action="continue_workflow",
            selected_workflow=current_workflow,
            reason="parse failed after retries",
        )

    def _fallback_start(
        self,
        instruction: str,
        observation: Observation,
        memory: LongHorizonMemory,
        available_tools: Optional[List[str]] = None,
    ) -> ExecutiveAction:
        logger.info("LLM unavailable; using deterministic start: estimate_location")
        return ExecutiveAction(
            action="call_tool",
            tool_name="estimate_location",
            arguments={"observation": {"pose": observation.pose.to_dict(), "step": observation.step, "metadata": observation.metadata}},
            reason="LLM client not available; deterministic location estimation first",
        )

    def _fallback_decide(self, context: Dict[str, Any]) -> ExecutiveAction:
        task_plan = context.get("task_plan")
        current_subtask = context.get("current_subtask")
        warnings = context.get("progress_warnings", [])
        completion_candidate = context.get("completion_candidate", False)
        active_workflow = self._get_current_workflow(context)

        for w in warnings:
            if w.get("warning_type") in ("skill_stuck", "collision", "off_navmesh"):
                return ExecutiveAction(
                    action="recover",
                    selected_workflow=active_workflow,
                    reason="Deterministic recovery triggered by progress warning",
                )

        if task_plan is None:
            return ExecutiveAction(
                action="call_tool",
                tool_name="decompose_task",
                reason="LLM unavailable; deterministic plan creation",
            )

        if completion_candidate:
            return ExecutiveAction(
                action="verify",
                selected_workflow=active_workflow,
                reason="Completion candidate present; deterministic verify request",
            )

        if current_subtask is None:
            return ExecutiveAction(
                action="start_subtask",
                selected_workflow=active_workflow,
                reason="LLM unavailable; start next pending subtask",
            )

        return ExecutiveAction(
            action="continue_workflow",
            selected_workflow=active_workflow,
            reason="LLM unavailable; continue current workflow",
        )

    @staticmethod
    def _get_current_workflow(context: Dict[str, Any]) -> Optional[WorkflowPhase]:
        active = context.get("active_workflow")
        if isinstance(active, WorkflowPhase):
            return active
        if isinstance(active, str):
            try:
                return WorkflowPhase(active)
            except ValueError:
                return None
        current_subtask = context.get("current_subtask")
        if current_subtask is not None and hasattr(current_subtask, "workflow_phase"):
            return current_subtask.workflow_phase
        return None
