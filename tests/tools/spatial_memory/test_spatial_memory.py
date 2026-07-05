"""Tests for SpatialMemory."""

from __future__ import annotations

import pytest

from i2o2i_nav.common.planning_types import (
    GroundedSpatialEntities,
    SpatialEntityCandidate,
)
import numpy as np

from i2o2i_nav.common.types import LocationState, Observation, Pose
from i2o2i_nav.tools.spatial_memory import (
    RuleSpatialMemory,
    create_spatial_memory,
)


def test_factory_default_backend_is_rule():
    mem = create_spatial_memory({})
    assert isinstance(mem, RuleSpatialMemory)


def test_factory_invalid_backend_raises():
    with pytest.raises(ValueError, match="unknown spatial_memory backend"):
        create_spatial_memory({"backend": "invalid"})


def test_update_adds_entities():
    mem = RuleSpatialMemory()
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    entities = GroundedSpatialEntities(
        raw_instruction="go to entrance",
        candidates=[
            SpatialEntityCandidate(
                entity_id="entrance_1",
                entity_type="entrance",
                name="Main Entrance",
                confidence=0.9,
            ),
        ],
    )
    mem.update(loc, obs, entities)
    results = mem.query("entrance")
    assert len(results) == 1
    assert results[0].entity_id == "entrance_1"
    assert results[0].visited_count == 1


def test_query_filters_by_building_and_floor():
    mem = RuleSpatialMemory()
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    entities = GroundedSpatialEntities(
        raw_instruction="find stairs",
        candidates=[
            SpatialEntityCandidate(entity_id="stair_a", entity_type="stair", confidence=0.8),
            SpatialEntityCandidate(entity_id="stair_b", entity_type="stair", confidence=0.6),
        ],
    )
    mem.update(loc, obs, entities)
    # Set building/floor on entries manually for filter test.
    mem.entries["stair_a"].building = "A"
    mem.entries["stair_a"].floor = "1F"
    mem.entries["stair_b"].building = "B"
    mem.entries["stair_b"].floor = "2F"

    assert len(mem.query("stair", building="A")) == 1
    assert mem.query("stair", building="A")[0].entity_id == "stair_a"
    assert len(mem.query("stair", floor="2F")) == 1
    assert mem.query("stair", floor="2F")[0].entity_id == "stair_b"


def test_mark_invalid_excludes_from_query():
    mem = RuleSpatialMemory()
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    entities = GroundedSpatialEntities(
        raw_instruction="go to entrance",
        candidates=[
            SpatialEntityCandidate(entity_id="entrance_1", entity_type="entrance", confidence=0.9),
        ],
    )
    mem.update(loc, obs, entities)
    mem.mark_invalid("entrance_1", "wrong entrance")
    assert len(mem.query("entrance")) == 0
    assert len(mem.query("entrance", include_invalid=True)) == 1


def test_reset_episode_clears_entries():
    mem = RuleSpatialMemory()
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    entities = GroundedSpatialEntities(
        raw_instruction="go to entrance",
        candidates=[
            SpatialEntityCandidate(entity_id="entrance_1", entity_type="entrance", confidence=0.9),
        ],
    )
    mem.update(loc, obs, entities)
    mem.reset_episode()
    assert len(mem.entries) == 0


def test_persist_prevents_reset():
    mem = RuleSpatialMemory(persist=True)
    loc = LocationState()
    obs = Observation(rgb_front=np.zeros((2, 2, 3), dtype=np.uint8), pose=Pose(0, 0, 0))
    entities = GroundedSpatialEntities(
        raw_instruction="go to entrance",
        candidates=[
            SpatialEntityCandidate(entity_id="entrance_1", entity_type="entrance", confidence=0.9),
        ],
    )
    mem.update(loc, obs, entities)
    mem.reset_episode()
    assert len(mem.entries) == 1
