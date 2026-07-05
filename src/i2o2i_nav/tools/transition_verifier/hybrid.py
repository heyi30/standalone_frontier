"""Hybrid transition verifier.

Rule hard constraints take precedence; LLM is used only for ambiguous or
low-confidence cases.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.types import (
    LocationState,
    Observation,
    PolicyResponse,
    TransitionVerdict,
    WorkflowPhase,
)
from i2o2i_nav.tools.long_horizon_memory import LongHorizonMemoryProtocol

from .base import TransitionVerifierProtocol
from .llm import LLMTransitionVerifier
from .rule import RuleTransitionVerifier


class HybridTransitionVerifier(TransitionVerifierProtocol):
    """Rule-first verifier with LLM fallback for ambiguous cases."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._rule = RuleTransitionVerifier(config)
        self._llm = LLMTransitionVerifier(config)

    def can_switch(
        self,
        current_workflow: WorkflowPhase,
        next_workflow: WorkflowPhase,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        rule_verdict = self._rule.can_switch(
            current_workflow, next_workflow, location_state, memory, spatial_memory, context
        )
        if rule_verdict.can_switch or location_state.confidence >= 0.8:
            return rule_verdict
        # Ambiguous case: could delegate to LLM in the future.
        return self._llm.can_switch(
            current_workflow, next_workflow, location_state, memory, spatial_memory, context
        )

    def is_subgoal_completed(
        self,
        workflow: WorkflowPhase,
        observation: Observation,
        location_state: LocationState,
        policy_response: PolicyResponse,
        spatial_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        rule_verdict = self._rule.is_subgoal_completed(
            workflow, observation, location_state, policy_response, spatial_memory, context
        )
        if rule_verdict.current_completed or location_state.confidence >= 0.8:
            return rule_verdict
        return self._llm.is_subgoal_completed(
            workflow, observation, location_state, policy_response, spatial_memory, context
        )

    def is_belief_consistent(
        self,
        location_state: LocationState,
        map_evidence: Optional[Dict[str, Any]],
        visual_evidence: Optional[Dict[str, Any]],
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
    ) -> TransitionVerdict:
        rule_verdict = self._rule.is_belief_consistent(
            location_state, map_evidence, visual_evidence, memory, spatial_memory
        )
        if rule_verdict.can_switch:
            return rule_verdict
        return self._llm.is_belief_consistent(
            location_state, map_evidence, visual_evidence, memory, spatial_memory
        )
