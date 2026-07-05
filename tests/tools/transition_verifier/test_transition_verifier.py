"""Tests for TransitionVerifier."""

from __future__ import annotations

import numpy as np
import pytest

from i2o2i_nav.common.types import (
    BuildingState,
    DomainState,
    FailureType,
    LocationState,
    Observation,
    Pose,
    PolicyResponse,
    WorkflowPhase,
)
from i2o2i_nav.tools.memory import LongHorizonMemory
from i2o2i_nav.tools.transition_verifier import TransitionVerifier


def test_can_switch_to_outdoor_requires_outdoor_domain():
    verifier = TransitionVerifier({})
    memory = LongHorizonMemory()

    outdoor_state = LocationState(domain_state=DomainState.OUTDOOR, building_state=BuildingState.UNKNOWN, confidence=0.8)
    verdict = verifier.can_switch(WorkflowPhase.EXIT_NAV, WorkflowPhase.OUTDOOR_ROUTE, outdoor_state, memory)
    assert verdict.can_switch is True

    indoor_state = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, confidence=0.8)
    verdict = verifier.can_switch(WorkflowPhase.EXIT_NAV, WorkflowPhase.OUTDOOR_ROUTE, indoor_state, memory)
    assert verdict.can_switch is False
    assert verdict.failure_type == FailureType.FALSE_EXIT


def test_exit_not_completed_in_transition_zone():
    verifier = TransitionVerifier({})
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(5.5, 2.5, 0))
    transition_state = LocationState(domain_state=DomainState.TRANSITION, building_state=BuildingState.SOURCE_BUILDING)
    response = PolicyResponse(stop=True)
    verdict = verifier.is_subgoal_completed(WorkflowPhase.EXIT_NAV, obs, transition_state, response)
    assert verdict.current_completed is False


def test_exit_completed_in_outdoor():
    verifier = TransitionVerifier({})
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(6.5, 2.5, 0))
    outdoor_state = LocationState(domain_state=DomainState.OUTDOOR, building_state=BuildingState.UNKNOWN, confidence=0.8)
    response = PolicyResponse(stop=True)
    verdict = verifier.is_subgoal_completed(WorkflowPhase.EXIT_NAV, obs, outdoor_state, response)
    assert verdict.current_completed is True


def test_belief_consistency_detects_conflict():
    verifier = TransitionVerifier({})
    memory = LongHorizonMemory()
    state = LocationState(domain_state=DomainState.OUTDOOR)
    verdict = verifier.is_belief_consistent(
        state,
        map_evidence={"domain": "indoor"},
        visual_evidence={"domain": "outdoor"},
        memory=memory,
    )
    assert verdict.can_switch is False
    assert verdict.failure_type == FailureType.MAP_VISUAL_CONFLICT


import pytest

from i2o2i_nav.tools.transition_verifier import (
    RuleTransitionVerifier,
    TransitionVerifier,
    TransitionVerifierProtocol,
    create_transition_verifier,
)


def test_factory_default_backend_is_rule():
    v = create_transition_verifier({})
    assert isinstance(v, RuleTransitionVerifier)


def test_factory_llm_backend():
    v = create_transition_verifier({"backend": "llm"})
    assert isinstance(v, TransitionVerifierProtocol)


def test_factory_hybrid_backend():
    v = create_transition_verifier({"backend": "hybrid"})
    assert isinstance(v, TransitionVerifierProtocol)


def test_factory_invalid_backend_raises():
    with pytest.raises(ValueError, match="unknown transition_verifier backend"):
        create_transition_verifier({"backend": "invalid"})


def test_new_import_path():
    v = TransitionVerifier({})
    assert isinstance(v, TransitionVerifierProtocol)
