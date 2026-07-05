"""Tests for location-state estimators (rule, LLM, hybrid)."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import pytest

from i2o2i_nav.common.types import DomainState, LocationState, Observation, Pose
from i2o2i_nav.coordinator.location_state import (
    LocationStateEstimatorProtocol,
    create_location_state_estimator,
)
from i2o2i_nav.coordinator.location_state.hybrid import HybridLocationStateEstimator
from i2o2i_nav.coordinator.location_state.llm import LLMLocationStateEstimator
from i2o2i_nav.coordinator.location_state.rule import RuleLocationStateEstimator
from i2o2i_nav.llm.base import BaseLLMClient


class FakeLLMClient(BaseLLMClient):
    """Deterministic fake LLM for location-state tests."""

    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.calls: List[List[Dict[str, Any]]] = []

    def is_available(self) -> bool:
        return True

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> str:
        self.calls.append(messages)
        if not self.responses:
            raise RuntimeError("no more fake responses")
        return self.responses.pop(0)


def _obs() -> Observation:
    return Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(1, 1, 0))


def test_rule_indoor_region():
    est = RuleLocationStateEstimator({})
    region = {"domain": "indoor", "building": "source_building", "floor": "1F", "place": "corridor"}
    state = est.estimate(_obs(), region)
    assert state.domain_state == DomainState.INDOOR
    assert state.building_state.value == "source_building"
    assert state.evidence["source"] == "rule"


def test_rule_outdoor_region():
    est = RuleLocationStateEstimator({})
    region = {"domain": "outdoor", "building": "unknown", "floor": "outdoor", "place": "sidewalk"}
    state = est.estimate(_obs(), region)
    assert state.domain_state == DomainState.OUTDOOR


def test_rule_unknown_region():
    est = RuleLocationStateEstimator({})
    state = est.estimate(_obs(), None)
    assert state.domain_state == DomainState.UNKNOWN
    assert state.confidence < 0.5


def test_rule_class_is_protocol():
    est = RuleLocationStateEstimator({})
    assert isinstance(est, LocationStateEstimatorProtocol)


def test_factory_rule_backend():
    est = create_location_state_estimator({"backend": "rule"})
    assert isinstance(est, RuleLocationStateEstimator)


def test_factory_llm_backend():
    est = create_location_state_estimator({"backend": "llm"})
    assert isinstance(est, LLMLocationStateEstimator)


def test_factory_hybrid_backend():
    est = create_location_state_estimator({"backend": "hybrid"})
    assert isinstance(est, HybridLocationStateEstimator)


def test_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        create_location_state_estimator({"backend": "invalid"})


def test_llm_valid_json():
    response = '{"domain": "outdoor", "building": "other", "floor": "outdoor", "place": "street", "near_entrance": false, "near_exit": false, "confidence": 0.85, "evidence": "visible sky"}'
    fake = FakeLLMClient([response])
    est = LLMLocationStateEstimator({"llm": {}})
    est.client = fake
    state = est.estimate(_obs())
    assert state.domain_state == DomainState.OUTDOOR
    assert state.confidence == pytest.approx(0.85)
    assert state.evidence["source"] == "llm"


def test_llm_invalid_json_falls_back_to_rule():
    fake = FakeLLMClient(["not json"])
    est = LLMLocationStateEstimator({"llm": {}})
    est.client = fake
    region = {"domain": "indoor", "building": "source_building", "floor": "1F"}
    state = est.estimate(_obs(), region)
    assert state.domain_state == DomainState.INDOOR
    assert state.evidence["source"] == "llm_fallback_rule"


def test_hybrid_uses_rule_without_llm_call():
    fake = FakeLLMClient([])
    est = HybridLocationStateEstimator({
        "llm": {},
        "rate_limit": {"call_every_n_steps": 10, "call_on_phase_boundary": False, "call_on_low_confidence": False},
    })
    est.llm.client = fake
    est._last_call_step = 0  # pretend we already called at step 0
    obs = _obs()
    obs.step = 1
    region = {"domain": "indoor", "building": "source_building", "floor": "1F"}
    state = est.estimate(obs, region)
    assert state.domain_state == DomainState.INDOOR
    assert state.evidence["source"] == "rule"
    assert len(fake.calls) == 0


def test_hybrid_calls_llm_every_n_steps():
    response = '{"domain": "outdoor", "building": "other", "floor": "outdoor", "place": "street", "near_entrance": false, "near_exit": false, "confidence": 0.9, "evidence": "sky visible"}'
    fake = FakeLLMClient([response, response])
    est = HybridLocationStateEstimator({
        "llm": {},
        "rate_limit": {"call_every_n_steps": 3, "call_on_phase_boundary": False, "call_on_low_confidence": False},
    })
    est.llm.client = fake
    obs = _obs()
    for step in range(4):
        obs.step = step
        est.estimate(obs)
    assert len(fake.calls) == 2  # step 0 and step 3


def test_hybrid_conflict_marks_unknown():
    response = '{"domain": "outdoor", "building": "other", "floor": "outdoor", "place": "street", "near_entrance": false, "near_exit": false, "confidence": 0.9, "evidence": "sky visible"}'
    fake = FakeLLMClient([response])
    est = HybridLocationStateEstimator({
        "llm": {},
        "fusion": {
            "prefer_sim_region_when_confident": False,
            "unknown_when_conflict": True,
            "contradiction_confidence_penalty": 0.2,
        },
    })
    est.llm.client = fake
    obs = _obs()
    obs.step = 0
    region = {"domain": "indoor", "building": "source_building", "floor": "1F"}
    state = est.estimate(obs, region)
    assert state.domain_state == DomainState.UNKNOWN
    assert state.evidence["conflicts"] == ["domain"]
