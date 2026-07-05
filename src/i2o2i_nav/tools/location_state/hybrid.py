"""Hybrid location-state estimator combining rule and LLM outputs."""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import BuildingState, DomainState, LocationState, Observation, WorkflowPhase
from .base import LocationStateEstimatorProtocol
from .llm import LLMLocationStateEstimator
from .rule import RuleLocationStateEstimator

_logger = get_logger("coordinator.location_state.hybrid")


class HybridLocationStateEstimator(LocationStateEstimatorProtocol):
    """Run rule estimator first; call LLM when useful and fuse outputs."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.rule = RuleLocationStateEstimator(config.get("rule", {}))
        self.llm = LLMLocationStateEstimator(config.get("llm", {}))
        self.fusion = dict(config.get("fusion", {}))
        self.rate_limit = dict(config.get("rate_limit", {}))

        self.fallback_on_error = bool(self.fusion.get("fallback_to_rule_on_error", True))
        self.prefer_sim = bool(self.fusion.get("prefer_sim_region_when_confident", True))
        self.min_llm_confidence = float(self.fusion.get("min_llm_confidence", 0.45))
        self.conflict_penalty = float(self.fusion.get("contradiction_confidence_penalty", 0.25))
        self.unknown_on_conflict = bool(self.fusion.get("unknown_when_conflict", True))

        self.call_every_n = max(1, int(self.rate_limit.get("call_every_n_steps", 5)))
        self.call_on_boundary = bool(self.rate_limit.get("call_on_phase_boundary", True))
        self.call_on_low_confidence = bool(self.rate_limit.get("call_on_low_confidence", True))

        self._last_call_step: Optional[int] = None
        self._last_phase: Optional[WorkflowPhase] = None
        self._low_confidence_threshold = 0.5

        self._last_rule_state: Optional[LocationState] = None
        self._last_llm_state: Optional[LocationState] = None

    def estimate(
        self,
        observation: Observation,
        sim_region: Optional[Dict[str, Any]] = None,
        current_phase: Optional[WorkflowPhase] = None,
    ) -> LocationState:
        rule_state = self.rule.estimate(observation, sim_region, current_phase)
        self._last_rule_state = rule_state

        if not self._should_call_llm(observation, rule_state, current_phase):
            rule_state.evidence["source"] = "rule"
            self._last_llm_state = None
            return rule_state

        self._last_call_step = observation.step
        self._last_phase = current_phase

        try:
            llm_state = self.llm.estimate(observation, sim_region, current_phase)
            self._last_llm_state = llm_state
        except Exception as exc:
            _logger.warning(f"hybrid LLM call failed: {exc}")
            self._last_llm_state = None
            if self.fallback_on_error:
                rule_state.evidence["source"] = "rule_llm_error_fallback"
                rule_state.evidence["llm_error"] = str(exc)
                return rule_state
            raise

        return self._fuse(rule_state, llm_state)

    @property
    def last_rule_state(self) -> Optional[LocationState]:
        return self._last_rule_state

    @property
    def last_llm_state(self) -> Optional[LocationState]:
        return self._last_llm_state

    def _should_call_llm(
        self,
        observation: Observation,
        rule_state: LocationState,
        current_phase: Optional[WorkflowPhase],
    ) -> bool:
        if self.call_on_boundary and current_phase != self._last_phase:
            return True
        if self.call_on_low_confidence and rule_state.confidence < self._low_confidence_threshold:
            return True
        if self._last_call_step is None:
            return True
        if observation.step - self._last_call_step >= self.call_every_n:
            return True
        return False

    def _fuse(self, rule_state: LocationState, llm_state: LocationState) -> LocationState:
        # If LLM confidence is too low, prefer rule.
        if llm_state.confidence < self.min_llm_confidence:
            rule_state.evidence["source"] = "rule_preferred"
            rule_state.evidence["llm_state_rejected"] = llm_state.to_dict()
            return rule_state

        # Check for contradictions on high-confidence fields.
        conflicts = []
        if rule_state.domain_state != DomainState.UNKNOWN and llm_state.domain_state != DomainState.UNKNOWN:
            if rule_state.domain_state != llm_state.domain_state:
                conflicts.append("domain")
        if rule_state.building_state != BuildingState.UNKNOWN and llm_state.building_state != BuildingState.UNKNOWN:
            if rule_state.building_state != llm_state.building_state:
                conflicts.append("building")

        final = llm_state
        if conflicts:
            if self.prefer_sim:
                final = rule_state
            if self.unknown_on_conflict:
                final.domain_state = DomainState.UNKNOWN if "domain" in conflicts else final.domain_state
                final.building_state = BuildingState.UNKNOWN if "building" in conflicts else final.building_state
            final.confidence = max(0.0, final.confidence - self.conflict_penalty)

        final.evidence = {
            "pose": final.evidence.get("pose"),
            "sim_region": final.evidence.get("sim_region"),
            "source": "hybrid",
            "rule_state": rule_state.to_dict(),
            "llm_state": llm_state.to_dict(),
            "conflicts": conflicts,
        }
        return final
