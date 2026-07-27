"""Hybrid spatial grounding.

Rule generates top-k candidates; LLM is used only for ambiguous cases.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from i2o2i_nav.common.planning_types import (
    EntityMatchResult,
    GroundedSpatialEntities,
)
from i2o2i_nav.common.types import LocationState, Observation
from i2o2i_nav.tools.spatial_memory import SpatialMemoryProtocol

from .base import SpatialGroundingProtocol
from .llm import LLMSpatialGrounding
from .rule import RuleSpatialGrounding


class HybridSpatialGrounding(SpatialGroundingProtocol):
    """Rule-first grounding with LLM fallback for ambiguous cases."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._rule = RuleSpatialGrounding(config)
        self._llm = LLMSpatialGrounding(config)

    def ground_targets(
        self,
        instruction: str,
        observation: Observation,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> GroundedSpatialEntities:
        rule_result = self._rule.ground_targets(
            instruction, observation, location_state, map_context, spatial_memory
        )
        if rule_result.confidence >= 0.8:
            return rule_result
        return self._llm.ground_targets(
            instruction, observation, location_state, map_context, spatial_memory
        )

    def match_entity(
        self,
        entity_type: str,
        candidates: List[Dict[str, Any]],
        observation: Observation,
        location_state: LocationState,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> EntityMatchResult:
        rule_result = self._rule.match_entity(
            entity_type, candidates, observation, location_state, spatial_memory
        )
        if rule_result.confidence >= 0.8:
            return rule_result
        return self._llm.match_entity(
            entity_type, candidates, observation, location_state, spatial_memory
        )
