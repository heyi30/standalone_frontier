"""Long-horizon memory package."""

from __future__ import annotations

from .base import LongHorizonMemoryProtocol
from .factory import create_long_horizon_memory
from .rule import RuleLongHorizonMemory

# Compatibility alias used throughout the codebase.
LongHorizonMemory = RuleLongHorizonMemory

__all__ = [
    "LongHorizonMemory",
    "LongHorizonMemoryProtocol",
    "RuleLongHorizonMemory",
    "create_long_horizon_memory",
]
