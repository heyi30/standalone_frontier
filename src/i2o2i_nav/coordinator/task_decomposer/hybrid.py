"""Hybrid task decomposer: try LLM, fall back to rule on failure/rejection."""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import GroundedGoal, TaskPlan
from i2o2i_nav.common.types import LocationState
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from .base import TaskDecomposerProtocol
from .llm import LLMTaskDecomposer
from .rule import RuleTaskDecomposer


_logger = get_logger("coordinator.task_decomposer.hybrid")


class HybridTaskDecomposer(TaskDecomposerProtocol):
    """Use LLM when available; otherwise fall back to rule-based decomposition."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm = LLMTaskDecomposer(config.get("llm", {}))
        self.rule = RuleTaskDecomposer(config)
        self.validation = dict(config.get("validation", {}))
        self.fallback_on_error = bool(self.validation.get("fallback_to_rule_on_error", True))

        self._last_llm_request: Optional[Dict[str, Any]] = None
        self._last_llm_response: Optional[str] = None
        self._last_validation_result: str = ""

    def resolve_goal(
        self,
        instruction: str,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        memory: Optional[LongHorizonMemory] = None,
    ) -> GroundedGoal:
        if not self.fallback_on_error:
            return self.llm.resolve_goal(instruction, location_state, map_context, memory)

        try:
            return self.llm.resolve_goal(instruction, location_state, map_context, memory)
        except Exception as exc:
            _logger.warning(f"hybrid resolve_goal LLM failed: {exc}")
            goal = self.rule.resolve_goal(instruction, location_state, map_context, memory)
            goal.evidence["source"] = "llm_fallback_rule"
            goal.evidence["llm_error"] = str(exc)
            return goal

    def decompose(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        memory: Optional[LongHorizonMemory] = None,
    ) -> TaskPlan:
        self._last_llm_request = None
        self._last_llm_response = None
        self._last_validation_result = ""

        if not self.fallback_on_error:
            return self.llm.decompose(instruction, location_state, grounded_goal, memory)

        try:
            plan = self.llm.decompose(instruction, location_state, grounded_goal, memory)
            self._last_llm_request = {"instruction": instruction, "location_state": location_state.to_dict()}
            self._last_llm_response = plan.evidence.get("raw_response_preview", "") if plan.evidence else None
            self._last_validation_result = "accepted"
            return plan
        except Exception as exc:
            _logger.warning(f"hybrid decompose LLM failed: {exc}")
            self._last_validation_result = f"rejected: {exc}"
            plan = self.rule.decompose(instruction, location_state, grounded_goal, memory)
            plan.rationale = f"LLM fallback to rule: {exc}"
            if plan.evidence is None:
                plan.evidence = {}
            plan.evidence["source"] = "llm_fallback_rule"
            plan.evidence["llm_error"] = str(exc)
            return plan

    @property
    def last_llm_request(self) -> Optional[Dict[str, Any]]:
        return self._last_llm_request

    @property
    def last_llm_response(self) -> Optional[str]:
        return self._last_llm_response

    @property
    def last_validation_result(self) -> str:
        return self._last_validation_result
