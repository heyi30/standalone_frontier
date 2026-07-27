"""Base protocol for spatial grounding."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.planning_types import (
    EntityMatchResult,
    GroundedSpatialEntities,
)
from i2o2i_nav.common.types import LocationState, Observation
from i2o2i_nav.tools.spatial_memory import SpatialMemoryProtocol


class SpatialGroundingProtocol(ABC):
    """Ground semantic targets to visual/map entities."""

    @abstractmethod
    def ground_targets(
        self,
        instruction: str,
        observation: Observation,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> GroundedSpatialEntities:
        """Ground semantic targets to visual/map entities."""
        raise NotImplementedError

    @abstractmethod
    def match_entity(
        self,
        entity_type: str,
        candidates: List[Dict[str, Any]],
        observation: Observation,
        location_state: LocationState,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> EntityMatchResult:
        """Select the best candidate entity for the current observation/state."""
        raise NotImplementedError
