"""Tests for SpatialGrounding."""

from __future__ import annotations

import pytest

import numpy as np

from i2o2i_nav.common.types import LocationState, Observation, Pose
from i2o2i_nav.tools.spatial_grounding import (
    HybridSpatialGrounding,
    LLMSpatialGrounding,
    RuleSpatialGrounding,
    create_spatial_grounding,
)


def test_factory_default_backend_is_rule():
    g = create_spatial_grounding({})
    assert isinstance(g, RuleSpatialGrounding)


def test_factory_llm_backend():
    g = create_spatial_grounding({"backend": "llm"})
    assert isinstance(g, LLMSpatialGrounding)


def test_factory_hybrid_backend():
    g = create_spatial_grounding({"backend": "hybrid"})
    assert isinstance(g, HybridSpatialGrounding)


def test_factory_invalid_backend_raises():
    with pytest.raises(ValueError, match="unknown spatial_grounding backend"):
        create_spatial_grounding({"backend": "invalid"})


def test_ground_targets_from_map_context():
    g = RuleSpatialGrounding({"top_k": 2})
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    map_context = {
        "entities": [
            {"entity_id": "entrance_1", "entity_type": "entrance", "name": "Main", "confidence": 0.9},
            {"entity_id": "entrance_2", "entity_type": "entrance", "name": "Side", "confidence": 0.6},
            {"entity_id": "entrance_3", "entity_type": "entrance", "name": "Back", "confidence": 0.3},
        ],
    }
    result = g.ground_targets("go to entrance", obs, loc, map_context=map_context)
    assert len(result.candidates) == 2
    assert result.selected_entity_id == "entrance_1"
    assert result.confidence == 0.9


def test_ground_targets_empty_map_context():
    g = RuleSpatialGrounding({})
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    result = g.ground_targets("go to entrance", obs, loc, map_context={})
    assert len(result.candidates) == 0
    assert result.selected_entity_id is None


def test_match_entity_selects_best_candidate():
    g = RuleSpatialGrounding({})
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    candidates = [
        {"entity_id": "a", "entity_type": "entrance", "confidence": 0.5},
        {"entity_id": "b", "entity_type": "entrance", "confidence": 0.9},
    ]
    result = g.match_entity("entrance", candidates, obs, loc)
    assert result.entity_id == "b"
    assert result.confidence == 0.9


def test_match_entity_no_candidates_returns_empty():
    g = RuleSpatialGrounding({})
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    result = g.match_entity("entrance", [], obs, loc)
    assert result.entity_id is None
    assert result.confidence == 0.0
