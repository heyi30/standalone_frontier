"""Factory for spatial memory backends."""

from __future__ import annotations

from typing import Any, Dict

from .base import SpatialMemoryProtocol
from .rule import RuleSpatialMemory


_BACKENDS = {
    "rule": RuleSpatialMemory,
}


def create_spatial_memory(
    config: Dict[str, Any] | None = None,
) -> SpatialMemoryProtocol:
    """Create a spatial memory instance from config.

    Supported backends: ``rule`` (default).
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "rule")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown spatial_memory backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    persist = bool(cfg.get("persist", False))
    return _BACKENDS[backend](persist=persist)
