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


COMBINED_SYSTEM_PROMPT = """You are a conservative task-planning module for an indoor-to-outdoor-to-indoor vision-language navigation agent.
Given the instruction, current location state, and scene metadata, ground the goal and produce an executable plan of subtasks.

Respond with a single JSON object:
{
  "goal": {
    "target_type": "poi" | "building" | "floor" | "coords" | "unknown",
    "target": "<human-readable target name>",
    "target_xy": [x, y] or null,
    "confidence": 0.0 - 1.0,
    "rationale": "<short explanation>"
  },
  "subtasks": [
    {
      "workflow_phase": "floor_transition" | "exit_nav" | "outdoor_route" | "entrance_grounding" | "post_entry_nav" | "done",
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

Workflow phase rules:
- floor_transition: navigate stairs/elevator to reach a different floor. Needed in
  TWO situations:
  (a) BEFORE exit_nav: if you are not yet on the exit floor of the current building,
      e.g. 2F → 1F to reach the exit.
  (b) AFTER entrance_grounding: if the target POI is on a different floor than the
      entrance floor of the target building, e.g. enter at 1F but POI is on B1.
- exit_nav: navigate to building exit door from inside. Needed when leaving a building
  to go outdoors.
- outdoor_route: navigate outdoor path/street between buildings. Needed when current
  building != target building.
- entrance_grounding: locate and enter the target building entrance from outside.
  Needed when arriving at a building from outdoors.
- post_entry_nav: navigate indoor from entrance to final destination within the same
  building.
- done: do NOT include — the final subtask already implies completion.

Goal grounding rules:
- Use scene_metadata.pois as the primary source for POI targets. Match by exact name,
  substring, alias, or clear semantic equivalent in the instruction.
- If a matched POI has "xy", copy it to goal.target_xy and the relevant subtask target_xy.
- If a matched POI has "building" or "floor", use those values when deciding subtasks.
- If no POI/building/floor can be grounded from instruction and metadata, set
  goal.target_type="unknown", goal.target="", goal.target_xy=null, confidence=0.0,
  and return one blocked/low-confidence first subtask with a rationale explaining
  missing grounding evidence.

Planning rules:
- Compare current location_state.building with the target building from scene metadata.
  Valid location_state building values are "source_building", "target_building",
  "other_building", and "unknown".
- If current building and target building differ, include this sequence in order:
  exit_nav → outdoor_route → entrance_grounding. If current floor is not the exit
  floor, put floor_transition before exit_nav.
- If current location is already outdoor, start with outdoor_route unless the agent is
  already at the target entrance.
- If current building already equals target building, skip exit_nav/outdoor_route/
  entrance_grounding and plan only required floor_transition/post_entry_nav.
- If target floor differs from current/entrance floor, include floor_transition before
  post_entry_nav.
- Never include duplicate consecutive phases. Never include "done".
- Use preferred_policy exactly as follows unless scene metadata says otherwise:
  floor_transition=uninavid, exit_nav=uninavid, outdoor_route=socialnav,
  entrance_grounding=uninavid, post_entry_nav=uninavid.

Output constraints:
- Return only valid JSON, no markdown, no comments, no trailing commas.
- Each subtask instruction should be short and directly executable by the selected policy.
- Confidence must be conservative: >=0.8 only when metadata strongly grounds the target;
  0.4-0.7 for plausible partial grounding; <0.4 for weak grounding.

Only output the JSON object."""


class LLMTaskDecomposer(TaskDecomposerProtocol):
    """Ground goals and decompose tasks using an LLM.

    Uses a single combined LLM call for both goal grounding and task
    decomposition.  When the cognitive-tool layer calls ``resolve_goal``
    followed by ``decompose``, the second call returns a cached plan
    (zero extra latency).
    """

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

        # Cache to avoid a second LLM call when resolve_goal → decompose.
        self._cached_plan: Optional[TaskPlan] = None
        self._cached_goal: Optional[GroundedGoal] = None

    # ── public API ────────────────────────────────────────────────────────

    def resolve_goal(
        self,
        instruction: str,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        memory: Optional[LongHorizonMemory] = None,
    ) -> GroundedGoal:
        context = map_context or self.config.get("scene_metadata", {})
        try:
            combined = self._call_combined(instruction, location_state, context)
        except Exception as exc:
            _logger.warning(f"LLM resolve_goal failed: {exc}")
            self._cached_plan = None
            return self._fallback_goal(instruction, location_state, context, error=str(exc))

        goal_validated = combined["goal"]

        confidence = goal_validated["confidence"]
        if confidence < self.min_goal_confidence:
            if self.allow_unknown_goal:
                goal_validated["target_type"] = "unknown"
                goal_validated["confidence"] = 0.0
            else:
                self._cached_plan = None
                return self._fallback_goal(
                    instruction, location_state, context,
                    error=f"confidence {confidence} below threshold {self.min_goal_confidence}"
                )

        goal = self._build_goal(instruction, goal_validated, combined["latency_ms"], combined["raw"])
        plan_validated = combined["plan"]
        subtasks = [
            self._to_subtask(idx, item)
            for idx, item in enumerate(plan_validated["subtasks"])
        ]
        self._cached_plan = self._build_plan(
            instruction, subtasks, combined["latency_ms"], combined["raw"],
            goal_type=goal_validated["target_type"],
        )
        self._cached_goal = goal
        return goal

    def decompose(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        memory: Optional[LongHorizonMemory] = None,
    ) -> TaskPlan:
        # Cache hit: resolve_goal already fetched the combined result.
        if self._cached_plan is not None and self._cached_goal is not None:
            plan = self._cached_plan
            plan.evidence["source"] = "llm_cached"
            self._cached_plan = None
            self._cached_goal = None
            return plan

        # Cache miss: do a standalone combined call.
        context = self.config.get("scene_metadata", {})
        try:
            combined = self._call_combined(instruction, location_state, context)
        except Exception as exc:
            _logger.warning(f"LLM decompose failed: {exc}")
            return self._fallback_plan(instruction, location_state, grounded_goal, error=str(exc))

        plan_validated = combined["plan"]
        subtasks = [
            self._to_subtask(idx, item)
            for idx, item in enumerate(plan_validated["subtasks"])
        ]
        return self._build_plan(
            instruction, subtasks, combined["latency_ms"], combined["raw"],
            goal_type=grounded_goal.target_type,
        )

    # ── combined call ─────────────────────────────────────────────────────

    def _call_combined(
        self,
        instruction: str,
        location_state: LocationState,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        messages = self._build_combined_messages(instruction, location_state, context)
        start = time.time()
        raw = self.client.chat(messages, temperature=self.temperature, json_mode=True)
        latency_ms = (time.time() - start) * 1000.0
        parsed = extract_json(raw)

        goal_validated = validate_grounded_goal_json(parsed.get("goal", {}))
        plan_validated = validate_task_plan_json({"subtasks": parsed.get("subtasks", [])})
        return {"goal": goal_validated, "plan": plan_validated, "latency_ms": latency_ms, "raw": raw}

    def _build_combined_messages(
        self,
        instruction: str,
        location_state: LocationState,
        context: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        text = "\n".join([
            f"Instruction: {instruction}",
            "Current location_state:",
            f"- domain: {location_state.domain_state.value}",
            f"- building: {location_state.building_state.value}",
            f"- floor: {location_state.floor_state}",
            f"- place: {location_state.place_state}",
            "Scene metadata:",
            f"{context}",
            "Return the combined goal + subtasks JSON now.",
        ])
        return [
            {"role": "system", "content": COMBINED_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]

    # ── result builders ───────────────────────────────────────────────────

    def _build_goal(
        self, instruction: str, validated: Dict[str, Any], latency_ms: float, raw: str,
    ) -> GroundedGoal:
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

    def _build_plan(
        self, instruction: str, subtasks: List[SubTask], latency_ms: float, raw: str,
        goal_type: str = "",
    ) -> TaskPlan:
        # Validate phases.
        invalid_phases = [
            s.workflow_phase.value for s in subtasks
            if s.workflow_phase.value not in VALID_WORKFLOW_PHASES
        ]
        if invalid_phases:
            raise ValueError(f"invalid workflow phases: {invalid_phases}")

        avg_confidence = sum(s.target.confidence for s in subtasks) / max(1, len(subtasks))
        if avg_confidence < self.min_plan_confidence:
            raise ValueError(
                f"avg plan confidence {avg_confidence} below threshold {self.min_plan_confidence}"
            )

        # Block first subtask if goal is ungrounded.
        if goal_type == "unknown" and subtasks:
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
