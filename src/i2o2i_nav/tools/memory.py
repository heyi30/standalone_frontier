"""Compatibility shim for long-horizon memory.

The implementation has moved to ``i2o2i_nav.tools.long_horizon_memory``.
This module re-exports the old names to avoid breaking existing imports.
"""

from __future__ import annotations

from i2o2i_nav.tools.long_horizon_memory import (
    LongHorizonMemory,
    LongHorizonMemoryProtocol,
    RuleLongHorizonMemory,
    create_long_horizon_memory,
)

__all__ = [
    "LongHorizonMemory",
    "LongHorizonMemoryProtocol",
    "RuleLongHorizonMemory",
    "create_long_horizon_memory",
]
