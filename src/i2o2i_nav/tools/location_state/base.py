"""Base protocol for location-state estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from i2o2i_nav.common.types import LocationState, Observation, WorkflowPhase


class LocationStateEstimatorProtocol(ABC):
    """Abstract protocol for estimating the agent's location state."""

    @abstractmethod
    def estimate(
        self,
        observation: Observation,
        sim_region: Optional[Dict[str, Any]] = None,
        current_phase: Optional[WorkflowPhase] = None,
    ) -> LocationState:
        """Return a LocationState given the latest observation and metadata."""
        raise NotImplementedError
