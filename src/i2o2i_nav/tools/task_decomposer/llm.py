"""LLM-based task decomposer and goal grounding."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import GroundedGoal, SubTask, TaskPlan
from i2o2i_nav.common.types import LocationState, WorkflowPhase
from i2o2i_nav.tools.memory import LongHorizonMemory
from .base import TaskDecomposerProtocol
from i2o2i_nav.llm.factory import create_llm_client
from i2o2i_nav.llm.image_utils import redact_image_base64
from i2o2i_nav.llm.json_utils import (
    extract_json,
    validate_grounded_goal_json,
    validate_task_plan_json,
    VALID_WORKFLOW_PHASES,
)


_logger = get_logger("coordinator.task_decomposer.llm")


GOAL_SYSTEM_PROMPT = """You are a goal-grounding module for a vision-language navigation agent.
Given the instruction, current location state, and scene metadata, ground the instruction to a concrete semantic target.

Respond with a single JSON object:
{
  "target_type": "poi" | "building" | "floor" | "coords" | "unknown",
  "target": "<human-readable target name>",
  "target_xy": [x, y] or null,
  "confidence": 0.0 - 1.0,
  "rationale": "<short explanation>"
}

Only output the JSON object."""


PLAN_SYSTEM_PROMPT = """You are a task-decomposition module for a vision-language navigation agent.
Given the instruction, grounded goal, and current location state, produce a plan of subtasks.

Respond with a single JSON object:
{
  "subtasks": [
    {
      "workflow_phase": "exit_nav" | "outdoor_route" | "entrance_grounding" | "post_entry_nav" | "floor_transition" | "done",
      "target_type": "poi" | "building" | "floor" | "coords" | "",
      "target": "<target name>",
      "target_xy": [x, y] or null,
      "preferred_policy": "uninavid" | "socialnav" | "omninav" | "",
      "instruction": "<concise subtask instruction>",
      "confidence": 0.0 - 1.0,
      "rationale": "<why this subtask is needed>"
    }
  ]
}

Only output the JSON object."""


class LLMTaskDecomposer(TaskDecomposerProtocol):
    """Ground goals and decompose tasks using an LLM."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm_config = dict(config.get("llm", {}))
        self.client = create_llm_client(self.llm_config)
        self.send_front_image = bool(self.llm_config.get("send_front_image", False))
        self.image_max_size = int(self.llm_config.get("image_max_size", 640))
        self.temperature = float(self.llm_config.get("temperature", 0.1))
        self.max_tokens = int(self.llm_config.get("max_tokens", 2048))

        self.validation = dict(config.get("validation", {}))
        self.fallback_on_error = bool(self.validation.get("fallback_to_rule_on_error", True))
        self.allow_unknown_goal = bool(self.validation.get("allow_blocked_unknown_goal", True))
        self.min_goal_confidence = float(self.validation.get("min_goal_confidence", 0.35))
        self.min_plan_confidence = float(self.validation.get("min_plan_confidence", 0.35))

        self.policy_preferences = config.get("policy_preferences", {
            "floor_transition": "uninavid",
            "exit_nav": "uninavid",
            "outdoor_route": "socialnav",
            "entrance_grounding": "uninavid",
            "post_entry_nav": "uninavid",
        })

    def resolve_goal(
        self,
        instruction: str,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        memory: Optional[LongHorizonMemory] = None,
    ) -> GroundedGoal:
        context = map_context or self.config.get("scene_metadata", {})
        messages = self._build_goal_messages(instruction, location_state, context)

        start = time.time()
        try:
            raw = self.client.chat(messages, temperature=self.temperature, json_mode=True)
            latency_ms = (time.time() - start) * 1000.0
            parsed = extract_json(raw)
            validated = validate_grounded_goal_json(parsed)
        except Exception as exc:
            _logger.warning(f"LLM resolve_goal failed: {exc}")
            return self._fallback_goal(instruction, location_state, context, error=str(exc))

        confidence = validated["confidence"]
        if confidence < self.min_goal_confidence:
            if self.allow_unknown_goal:
                validated["target_type"] = "unknown"
                validated["confidence"] = 0.0
            else:
                return self._fallback_goal(
                    instruction, location_state, context,
                    error=f"confidence {confidence} below threshold {self.min_goal_confidence}"
                )

        return GroundedGoal(
            raw_instruction=instruction,
            target_name=validated["target"],
            target_type=validated["target_type"],
            target_building="",
            target_floor="",
            target_place="",
            target_xy=tuple(validated["target_xy"]) if validated["target_xy"] else None,
            confidence=validated["confidence"],
            evidence={
                "source": "llm",
                "latency_ms": latency_ms,
                "model": self.llm_config.get("model", "unknown"),
                "llm_rationale": validated["rationale"],
                "raw_response_preview": redact_image_base64(raw)[:500],
            },
        )

    def decompose(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        memory: Optional[LongHorizonMemory] = None,
    ) -> TaskPlan:
        context = self.config.get("scene_metadata", {})
        messages = self._build_plan_messages(instruction, location_state, grounded_goal, context)

        start = time.time()
        try:
            raw = self.client.chat(messages, temperature=self.temperature, json_mode=True)
            latency_ms = (time.time() - start) * 1000.0
            parsed = extract_json(raw)
            validated = validate_task_plan_json(parsed)
        except Exception as exc:
            _logger.warning(f"LLM decompose failed: {exc}")
            return self._fallback_plan(instruction, location_state, grounded_goal, error=str(exc))

        subtasks = [
            self._to_subtask(idx, item)
            for idx, item in enumerate(validated["subtasks"])
        ]

        # Validate phases are allowed.
        invalid_phases = [s.workflow_phase.value for s in subtasks if s.workflow_phase.value not in VALID_WORKFLOW_PHASES]
        if invalid_phases:
            return self._fallback_plan(
                instruction, location_state, grounded_goal,
                error=f"invalid workflow phases: {invalid_phases}"
            )

        # Low-confidence plan fallback.
        avg_confidence = sum(s.target.confidence for s in subtasks) / max(1, len(subtasks))
        if avg_confidence < self.min_plan_confidence:
            return self._fallback_plan(
                instruction, location_state, grounded_goal,
                error=f"avg plan confidence {avg_confidence} below threshold {self.min_plan_confidence}"
            )

        # Block ungrounded goal.
        if grounded_goal.target_type == "unknown" and subtasks:
            subtasks[0].status = "blocked"
            subtasks[0].preconditions.append("goal_must_be_grounded")

        return TaskPlan(
            task_id=self._task_id(instruction),
            raw_instruction=instruction,
            subtasks=subtasks,
            current_index=0,
            version=1,
            rationale=f"LLM decomposition ({len(subtasks)} subtasks, avg confidence {avg_confidence:.2f}).",
            evidence={
                "source": "llm",
                "latency_ms": latency_ms,
                "model": self.llm_config.get("model", "unknown"),
                "raw_response_preview": redact_image_base64(raw)[:500],
            },
        )

    def _build_goal_messages(
        self,
        instruction: str,
        location_state: LocationState,
        context: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        text = (
            f"Instruction: {instruction}\n"
            f"Current location: domain={location_state.domain_state.value}, "
            f"building={location_state.building_state.value}, floor={location_state.floor_state}, "
            f"place={location_state.place_state}\n"
            f"Scene metadata: {context}"
        )
        return [
            {"role": "system", "content": GOAL_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]

    def _build_plan_messages(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        context: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        text = (
            f"Instruction: {instruction}\n"
            f"Grounded goal: {grounded_goal.to_dict()}\n"
            f"Current location: domain={location_state.domain_state.value}, "
            f"building={location_state.building_state.value}, floor={location_state.floor_state}, "
            f"place={location_state.place_state}\n"
            f"Scene metadata: {context}"
        )
        return [
            {"role": "system", "content": PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]

    def _to_subtask(self, index: int, item: Dict[str, Any]) -> SubTask:
        phase_value = item["workflow_phase"]
        try:
            phase = WorkflowPhase(phase_value)
        except ValueError:
            phase = WorkflowPhase.UNKNOWN

        target = GroundedGoal(
            raw_instruction=item.get("instruction", ""),
            target_name=item["target"],
            target_type=item["target_type"],
            target_building="",
            target_floor="",
            target_place="",
            target_xy=tuple(item["target_xy"]) if item["target_xy"] else None,
            confidence=item["confidence"],
            evidence={"rationale": item.get("rationale", "")},
        )

        preferred_policy = item.get("preferred_policy") or self.policy_preferences.get(phase_value, "uninavid")
        return SubTask(
            subtask_id=f"subtask_{index:03d}_{phase_value}",
            workflow_phase=phase,
            instruction=item["instruction"],
            target=target,
            preferred_policy=preferred_policy,
            preconditions=[f"can_enter_{phase_value}"],
            completion_criteria=[f"verifier_confirms_{phase_value}"],
            required_evidence=["location_state"],
            status="pending",
        )

    def _fallback_goal(
        self,
        instruction: str,
        location_state: LocationState,
        context: Dict[str, Any],
        error: str,
    ) -> GroundedGoal:
        from .rule import RuleTaskDecomposer

        rule = RuleTaskDecomposer({"scene_metadata": context, "policy_preferences": self.policy_preferences})
        goal = rule.resolve_goal(instruction, location_state, context)
        goal.evidence["source"] = "llm_fallback_rule"
        goal.evidence["llm_error"] = error
        goal.confidence = max(0.0, goal.confidence - 0.2)
        return goal

    def _fallback_plan(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        error: str,
    ) -> TaskPlan:
        from .rule import RuleTaskDecomposer

        context = self.config.get("scene_metadata", {})
        rule = RuleTaskDecomposer({"scene_metadata": context, "policy_preferences": self.policy_preferences})
        plan = rule.decompose(instruction, location_state, grounded_goal)
        plan.rationale = f"LLM fallback to rule: {error}"
        if plan.evidence is None:
            plan.evidence = {}
        plan.evidence["source"] = "llm_fallback_rule"
        plan.evidence["llm_error"] = error
        return plan

    def _task_id(self, instruction: str) -> str:
        import hashlib
        return f"task_{hashlib.md5(instruction.encode('utf-8')).hexdigest()[:8]}"
