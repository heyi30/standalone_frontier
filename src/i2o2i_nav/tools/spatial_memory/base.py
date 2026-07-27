"""Base protocol for spatial memory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.planning_types import GroundedSpatialEntities, SpatialMemoryEntry
from i2o2i_nav.common.types import LocationState, Observation


class SpatialMemoryProtocol(ABC):
    """Maintain spatial entities and topological memory."""

    @abstractmethod
    def update(
        self,
        location_state: LocationState,
        observation: Observation,
        entities: Optional[GroundedSpatialEntities] = None,
    ) -> None:
        """Update spatial/topological memory from current observation."""
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        query_type: str,
        building: Optional[str] = None,
        floor: Optional[str] = None,
        include_invalid: bool = False,
    ) -> List[SpatialMemoryEntry]:
        """Query remembered entities by type/building/floor."""
        raise NotImplementedError

    @abstractmethod
    def mark_invalid(self, entity_id: str, reason: str) -> None:
        """Mark an entity as invalid or failed."""
        raise NotImplementedError

    @abstractmethod
    def reset_episode(self) -> None:
        """Clear episode-local state while preserving persistent entries if enabled."""
        raise NotImplementedError

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory to a dict."""
        raise NotImplementedError
