"""LLM-based spatial grounding (skeleton).

Full implementation should use a multimodal LLM to match visual entities with
map/POI candidates and return structured ``GroundedSpatialEntities``.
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
from .rule import RuleSpatialGrounding


class LLMSpatialGrounding(SpatialGroundingProtocol):
    """Spatial grounding with optional LLM reasoning.

    Current implementation falls back to rule-based logic. LLM reasoning can be
    added later without changing the interface.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._rule = RuleSpatialGrounding(config)

    def ground_targets(
        self,
        instruction: str,
        observation: Observation,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> GroundedSpatialEntities:
        return self._rule.ground_targets(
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
        return self._rule.match_entity(
            entity_type, candidates, observation, location_state, spatial_memory
        )
