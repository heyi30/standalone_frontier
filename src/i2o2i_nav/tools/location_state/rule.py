"""Rule-based location state estimator."""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.types import BuildingState, DomainState, LocationState, Observation, WorkflowPhase
from .base import LocationStateEstimatorProtocol


class RuleLocationStateEstimator(LocationStateEstimatorProtocol):
    """Estimate domain/building/floor/place from pose and scene annotations."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def estimate(
        self,
        observation: Observation,
        sim_region: Optional[Dict[str, Any]] = None,
        current_phase: Optional[WorkflowPhase] = None,
    ) -> LocationState:
        region = sim_region or observation.metadata.get("region", {})
        domain = region.get("domain", "unknown")
        building = region.get("building", "unknown")
        floor = region.get("floor", "unknown")
        place = region.get("place", "unknown")

        domain_state = DomainState(domain) if domain in [e.value for e in DomainState] else DomainState.UNKNOWN
        building_state = BuildingState(building) if building in [e.value for e in BuildingState] else BuildingState.UNKNOWN

        evidence = {
            "pose": observation.pose.to_dict(),
            "sim_region": region,
            "source": "rule",
        }

        # If domain is transition, keep previous domain in evidence but mark as transition.
        if domain_state == DomainState.TRANSITION:
            evidence["previous_domain_guess"] = self._guess_domain_from_phase(current_phase)

        return LocationState(
            domain_state=domain_state,
            building_state=building_state,
            floor_state=str(floor),
            place_state=str(place),
            workflow_phase=current_phase or WorkflowPhase.EXIT_NAV,
            confidence=0.8 if domain_state != DomainState.UNKNOWN else 0.2,
            evidence=evidence,
        )

    def _guess_domain_from_phase(self, phase: Optional[WorkflowPhase]) -> str:
        if phase == WorkflowPhase.EXIT_NAV:
            return "indoor"
        if phase == WorkflowPhase.OUTDOOR_ROUTE:
            return "outdoor"
        if phase == WorkflowPhase.ENTRANCE_GROUNDING:
            return "outdoor"
        if phase == WorkflowPhase.POST_ENTRY_NAV:
            return "indoor"
        return "unknown"
