"""Ensure IsaacSim imports remain lazy and the factory is importable in plain Python."""

from __future__ import annotations

import sys


def test_factory_import_does_not_require_isaacsim() -> None:
    """Importing the simulator factory must not load omni/isaacsim modules."""
    from i2o2i_nav.sim.factory import create_simulator

    assert "omni" not in sys.modules
    assert "isaacsim" not in sys.modules


def test_mock_backend_does_not_import_isaacsim() -> None:
    """Creating a mock simulator must not trigger IsaacSim imports."""
    from i2o2i_nav.sim.factory import create_simulator

    sim = create_simulator({"backend": "mock"})
    try:
        assert "omni" not in sys.modules
        assert "isaacsim" not in sys.modules
    finally:
        sim.close()


def test_isaac_env_module_importable_without_isaacsim() -> None:
    """The isaac_env adapter module itself can be imported without IsaacSim."""
    from i2o2i_nav.sim import isaac_env

    assert isaac_env.IsaacSimSimulator is not None
