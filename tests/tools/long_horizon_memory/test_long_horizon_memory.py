"""Tests for LongHorizonMemory."""

from __future__ import annotations

from i2o2i_nav.common.types import FailureType, LocationState, Pose
from i2o2i_nav.tools.memory import LongHorizonMemory


def test_memory_rejects_failed_portal():
    memory = LongHorizonMemory()
    memory.mark_failure(FailureType.FALSE_EXIT, {"portal": "north_exit"})
    assert "north_exit" in memory.rejected_portals
    assert memory.query_candidates("portal") == []


def test_memory_verified_portal_excludes_rejected():
    memory = LongHorizonMemory()
    memory.mark_verified(portal="north_exit")
    memory.mark_failure(FailureType.FALSE_EXIT, {"portal": "south_exit"})
    assert memory.query_candidates("portal") == ["north_exit"]


def test_memory_route_progress():
    memory = LongHorizonMemory()
    memory.update_route_progress(0.5)
    memory.update_route_progress(0.3)
    assert memory.route_progress == 0.5


def test_memory_recovery_anchor():
    memory = LongHorizonMemory()
    memory.update_last_reliable_pose(Pose(1, 2, 0.5))
    assert memory.get_recovery_anchor() == Pose(1, 2, 0.5)


import pytest

from i2o2i_nav.tools.long_horizon_memory import (
    LongHorizonMemory,
    LongHorizonMemoryProtocol,
    RuleLongHorizonMemory,
    create_long_horizon_memory,
)


def test_factory_default_backend_is_rule():
    mem = create_long_horizon_memory({})
    assert isinstance(mem, RuleLongHorizonMemory)


def test_factory_invalid_backend_raises():
    with pytest.raises(ValueError, match="unknown long_horizon_memory backend"):
        create_long_horizon_memory({"backend": "invalid"})


def test_new_import_path():
    mem = LongHorizonMemory()
    assert isinstance(mem, LongHorizonMemoryProtocol)
    mem.mark_verified(portal="east_exit")
    assert "east_exit" in mem.verified_portals
