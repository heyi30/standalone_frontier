"""Rule-based in-memory spatial memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.planning_types import (
    GroundedSpatialEntities,
    SpatialEntityCandidate,
    SpatialMemoryEntry,
)
from i2o2i_nav.common.types import LocationState, Observation

from .base import SpatialMemoryProtocol


@dataclass
class RuleSpatialMemory(SpatialMemoryProtocol):
    """In-memory spatial entity and topological memory."""

    entries: Dict[str, SpatialMemoryEntry] = field(default_factory=dict)
    persist: bool = False

    def update(
        self,
        location_state: LocationState,
        observation: Observation,
        entities: Optional[GroundedSpatialEntities] = None,
    ) -> None:
        building = location_state.building_state.value
        floor = location_state.floor_state
        if entities:
            for candidate in entities.candidates:
                self._upsert(candidate, building, floor)
        # Optionally anchor observed raw data if no entities are provided.
        if observation and getattr(observation, "image", None) is not None and entities is None:
            # Placeholder: future versions may derive entities from observations.
            pass

    def _upsert(
        self,
        candidate: SpatialEntityCandidate,
        building: str,
        floor: str,
    ) -> None:
        entity_id = candidate.entity_id
        if entity_id in self.entries:
            entry = self.entries[entity_id]
            entry.visited_count += 1
            entry.confidence = max(entry.confidence, candidate.confidence)
            if candidate.pose is not None:
                entry.pose = candidate.pose
            return
        self.entries[entity_id] = SpatialMemoryEntry(
            entity_id=entity_id,
            entity_type=candidate.entity_type,
            name=candidate.name,
            building=building,
            floor=floor,
            pose=candidate.pose,
            region=candidate.region,
            confidence=candidate.confidence,
            visited_count=1,
            source=candidate.source,
            evidence=candidate.evidence,
        )

    def query(
        self,
        query_type: str,
        building: Optional[str] = None,
        floor: Optional[str] = None,
        include_invalid: bool = False,
    ) -> List[SpatialMemoryEntry]:
        results: List[SpatialMemoryEntry] = []
        for entry in self.entries.values():
            if entry.entity_type != query_type:
                continue
            if not include_invalid and entry.invalid:
                continue
            if building is not None and entry.building != building:
                continue
            if floor is not None and entry.floor != floor:
                continue
            results.append(entry)
        return sorted(results, key=lambda e: e.confidence, reverse=True)

    def mark_invalid(self, entity_id: str, reason: str) -> None:
        if entity_id in self.entries:
            entry = self.entries[entity_id]
            entry.invalid = True
            entry.invalid_reason = reason

    def reset_episode(self) -> None:
        if self.persist:
            # Keep persistent entries but reset episode-only flags if added later.
            return
        self.entries.clear()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "persist": self.persist,
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
        }
