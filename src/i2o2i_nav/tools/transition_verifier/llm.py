"""LLM-based transition verifier (skeleton).

Full implementation should parse structured JSON into ``TransitionVerdict``
while preserving rule hard constraints.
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
from .rule import RuleTransitionVerifier


class LLMTransitionVerifier(TransitionVerifierProtocol):
    """Transition verifier with optional LLM reasoning.

    Current implementation falls back to rule-based logic. LLM reasoning can be
    added later for ambiguous cases without changing the interface.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._rule = RuleTransitionVerifier(config)

    def can_switch(
        self,
        current_workflow: WorkflowPhase,
        next_workflow: WorkflowPhase,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        return self._rule.can_switch(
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
        return self._rule.is_subgoal_completed(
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
        return self._rule.is_belief_consistent(
            location_state, map_evidence, visual_evidence, memory, spatial_memory
        )
