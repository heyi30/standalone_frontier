"""Rule-based spatial grounding."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from i2o2i_nav.common.planning_types import (
    EntityMatchResult,
    GroundedSpatialEntities,
    SpatialEntityCandidate,
)
from i2o2i_nav.common.types import LocationState, Observation
from i2o2i_nav.tools.spatial_memory import SpatialMemoryProtocol

from .base import SpatialGroundingProtocol


class RuleSpatialGrounding(SpatialGroundingProtocol):
    """Ground semantic targets using map entities and simple heuristics."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.top_k = int(config.get("top_k", 5))

    def ground_targets(
        self,
        instruction: str,
        observation: Observation,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> GroundedSpatialEntities:
        candidates: List[SpatialEntityCandidate] = []
        entities = (map_context or {}).get("entities", []) or []
        for entity in entities[: self.top_k]:
            candidates.append(self._to_candidate(entity))

        selected_id = None
        if candidates:
            best = max(candidates, key=lambda c: c.confidence)
            if best.confidence > 0.0:
                selected_id = best.entity_id

        return GroundedSpatialEntities(
            raw_instruction=instruction,
            candidates=candidates,
            selected_entity_id=selected_id,
            confidence=max((c.confidence for c in candidates), default=0.0),
            evidence={"source": "rule", "entity_count": len(candidates)},
        )

    def match_entity(
        self,
        entity_type: str,
        candidates: List[Dict[str, Any]],
        observation: Observation,
        location_state: LocationState,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> EntityMatchResult:
        typed = [c for c in candidates if c.get("entity_type") == entity_type]
        if not typed:
            return EntityMatchResult(
                entity_id=None,
                entity_type=entity_type,
                confidence=0.0,
                source="rule",
                reason=f"no candidates of type {entity_type}",
            )
        # Simple heuristic: prefer candidates with highest confidence.
        best = max(typed, key=lambda c: float(c.get("confidence", 0.0)))
        return EntityMatchResult(
            entity_id=best.get("entity_id"),
            entity_type=entity_type,
            confidence=float(best.get("confidence", 0.0)),
            source="rule",
            reason="highest confidence candidate",
            evidence=best,
        )

    def _to_candidate(self, entity: Dict[str, Any]) -> SpatialEntityCandidate:
        return SpatialEntityCandidate(
            entity_id=str(entity.get("entity_id", "")),
            entity_type=str(entity.get("entity_type", "")),
            name=str(entity.get("name", "")),
            confidence=float(entity.get("confidence", 0.0)),
            source="map_context",
            evidence=entity,
        )
