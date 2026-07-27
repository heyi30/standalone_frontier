"""Rule-based transition verifier."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from i2o2i_nav.common.types import (
    BuildingState,
    DomainState,
    FailureType,
    LocationState,
    Observation,
    PolicyResponse,
    TransitionVerdict,
    WorkflowPhase,
)
from i2o2i_nav.tools.long_horizon_memory import LongHorizonMemoryProtocol

from .base import TransitionVerifierProtocol


class RuleTransitionVerifier(TransitionVerifierProtocol):
    """Verify whether a workflow handoff is justified."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.outdoor_min_confidence = float(config.get("outdoor_min_confidence", 0.5))
        self.entrance_radius = float(config.get("entrance_radius", 1.0))

    def can_switch(
        self,
        current_workflow: WorkflowPhase,
        next_workflow: WorkflowPhase,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        reason = ""
        missing: List[str] = []

        if next_workflow == WorkflowPhase.FLOOR_TRANSITION:
            ok, reason = self._check_floor_transition_precondition(location_state, memory, context)
            if not ok:
                missing.append("floor_mismatch_and_indoor_domain")
        elif next_workflow == WorkflowPhase.EXIT_NAV:
            ok, reason = self._check_exit_nav_precondition(location_state, memory, context)
            if not ok:
                missing.append("exit_floor_not_reached")
        elif next_workflow == WorkflowPhase.OUTDOOR_ROUTE:
            ok, reason = self._check_outdoor_route_precondition(location_state, memory)
            if not ok:
                missing.append("outdoor_domain_confirmed")
        elif next_workflow == WorkflowPhase.ENTRANCE_GROUNDING:
            ok, reason = self._check_entrance_grounding_precondition(location_state, memory)
            if not ok:
                missing.append("near_target_entrance")
        elif next_workflow == WorkflowPhase.POST_ENTRY_NAV:
            ok, reason = self._check_post_entry_precondition(location_state, memory)
            if not ok:
                missing.append("inside_target_building")
        else:
            ok = True
            reason = "no specific precondition"

        return TransitionVerdict(
            can_switch=ok,
            current_completed=ok,
            next_precondition_ok=ok,
            confidence=location_state.confidence if ok else 0.0,
            missing_evidence=missing,
            failure_type=FailureType.NONE if ok else FailureType.FALSE_EXIT,
            reason=reason,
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
        missing: List[str] = []
        reason = ""
        completed = False

        if workflow == WorkflowPhase.FLOOR_TRANSITION:
            completed, reason = self._is_floor_transition_completed(location_state, context)
            if not completed:
                missing.append("target_floor_not_reached")
        elif workflow == WorkflowPhase.EXIT_NAV:
            completed, reason = self._is_exit_completed(location_state, policy_response)
            if not completed:
                missing.append("outdoor_domain_and_portal")
        elif workflow == WorkflowPhase.OUTDOOR_ROUTE:
            completed, reason = self._is_outdoor_route_completed(location_state, observation)
            if not completed:
                missing.append("near_target_entrance")
        elif workflow == WorkflowPhase.ENTRANCE_GROUNDING:
            completed, reason = self._is_entrance_completed(location_state)
            if not completed:
                missing.append("target_building_identity")
        elif workflow == WorkflowPhase.POST_ENTRY_NAV:
            completed = policy_response.stop or policy_response.arrive_pred > 0.5
            reason = "post-entry stop signal" if completed else "not yet arrived"
            if not completed:
                missing.append("final_goal_reached")
        else:
            completed = policy_response.stop
            reason = "generic stop signal"

        return TransitionVerdict(
            can_switch=False,
            current_completed=completed,
            next_precondition_ok=False,
            confidence=location_state.confidence if completed else 0.0,
            missing_evidence=missing,
            failure_type=FailureType.NONE,
            reason=reason,
        )

    def is_belief_consistent(
        self,
        location_state: LocationState,
        map_evidence: Optional[Dict[str, Any]],
        visual_evidence: Optional[Dict[str, Any]],
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
    ) -> TransitionVerdict:
        conflicts: List[str] = []
        if map_evidence and visual_evidence:
            if map_evidence.get("domain") != visual_evidence.get("domain"):
                conflicts.append("domain mismatch between map and visual")
        consistent = len(conflicts) == 0
        return TransitionVerdict(
            can_switch=consistent,
            current_completed=consistent,
            next_precondition_ok=consistent,
            confidence=location_state.confidence,
            missing_evidence=conflicts,
            failure_type=FailureType.NONE if consistent else FailureType.MAP_VISUAL_CONFLICT,
            reason="beliefs consistent" if consistent else f"conflicts: {conflicts}",
        )

    # ── Internal checks ──────────────────────────────────────────────────

    def _check_floor_transition_precondition(
        self,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        context: Optional[Dict[str, Any]] = None,
    ) -> tuple[bool, str]:
        if location_state.domain_state != DomainState.INDOOR:
            return False, f"domain={location_state.domain_state.value}, floor transition only applies indoors"
        target_floor = (context or {}).get("target_floor", "")
        if target_floor and location_state.floor_state == target_floor:
            return False, f"already at target floor {target_floor}"
        return True, "indoor domain with floor mismatch"

    def _check_exit_nav_precondition(
        self,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        context: Optional[Dict[str, Any]] = None,
    ) -> tuple[bool, str]:
        if location_state.domain_state not in (DomainState.INDOOR, DomainState.TRANSITION, DomainState.UNKNOWN):
            return False, f"domain={location_state.domain_state.value}, cannot enter exit_nav"
        target_floor = (context or {}).get("target_floor", "")
        if target_floor and location_state.floor_state != target_floor:
            return False, f"exit floor {target_floor} not reached (current {location_state.floor_state})"
        return True, "can enter exit_nav"

    def _check_outdoor_route_precondition(
        self, location_state: LocationState, memory: LongHorizonMemoryProtocol
    ) -> tuple[bool, str]:
        if location_state.domain_state == DomainState.OUTDOOR and location_state.confidence >= self.outdoor_min_confidence:
            return True, "confirmed outdoor domain"
        if location_state.domain_state == DomainState.SEMI_OUTDOOR:
            return False, "semi_outdoor: need further verification"
        return False, f"domain={location_state.domain_state.value}, not confirmed outdoor"

    def _check_entrance_grounding_precondition(
        self, location_state: LocationState, memory: LongHorizonMemoryProtocol
    ) -> tuple[bool, str]:
        if location_state.domain_state in (DomainState.OUTDOOR, DomainState.TRANSITION):
            return True, "near target entrance area"
        return False, "not in outdoor/transition domain"

    def _check_post_entry_precondition(
        self, location_state: LocationState, memory: LongHorizonMemoryProtocol
    ) -> tuple[bool, str]:
        if location_state.building_state == BuildingState.TARGET_BUILDING:
            return True, "inside target building"
        return False, f"building={location_state.building_state.value}, not target"

    def _is_floor_transition_completed(
        self,
        location_state: LocationState,
        context: Optional[Dict[str, Any]] = None,
    ) -> tuple[bool, str]:
        target_floor = (context or {}).get("target_floor", "")
        if location_state.domain_state != DomainState.INDOOR:
            return False, f"domain={location_state.domain_state.value}, expected indoor"
        if target_floor and location_state.floor_state != target_floor:
            return False, f"floor={location_state.floor_state}, target={target_floor}"
        if location_state.confidence < self.outdoor_min_confidence:
            return False, f"floor reached but confidence={location_state.confidence:.2f}"
        return True, f"reached target floor {target_floor} indoors"

    def _is_exit_completed(
        self, location_state: LocationState, policy_response: PolicyResponse
    ) -> tuple[bool, str]:
        if location_state.domain_state == DomainState.OUTDOOR and location_state.confidence >= self.outdoor_min_confidence:
            return True, "outdoor domain confirmed"
        if policy_response.stop and location_state.domain_state != DomainState.OUTDOOR:
            return False, f"stop signal but domain={location_state.domain_state.value}"
        return False, f"domain={location_state.domain_state.value}"

    def _is_outdoor_route_completed(
        self, location_state: LocationState, observation: Observation
    ) -> tuple[bool, str]:
        if location_state.domain_state == DomainState.TRANSITION and location_state.building_state == BuildingState.TARGET_BUILDING:
            return True, "reached target entrance transition zone"
        return False, "not yet at target entrance"

    def _is_entrance_completed(self, location_state: LocationState) -> tuple[bool, str]:
        if location_state.building_state == BuildingState.TARGET_BUILDING:
            return True, "entered target building"
        return False, f"building={location_state.building_state.value}"
