"""Simulator factory."""

from __future__ import annotations

from typing import Any, Dict

from i2o2i_nav.sim.base import BaseSimulator
from i2o2i_nav.sim.mock import MockSimulator


def create_simulator(config: Dict[str, Any]) -> BaseSimulator:
    backend = config.get("backend", "mock")
    if backend == "mock":
        return MockSimulator(config)
    if backend == "isaac_sim":
        from i2o2i_nav.sim.isaac_env import IsaacSimSimulator
        return IsaacSimSimulator(config)
    if backend == "habitat_gs":
        from i2o2i_nav.sim.habitat_gs_env import HabitatGSSimulator
        return HabitatGSSimulator(config)
    raise ValueError(f"Unsupported simulator backend: {backend}")
