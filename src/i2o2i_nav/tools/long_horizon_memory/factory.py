"""Factory for long-horizon memory backends."""

from __future__ import annotations

from typing import Any, Dict

from .base import LongHorizonMemoryProtocol
from .rule import RuleLongHorizonMemory


_BACKENDS = {
    "rule": RuleLongHorizonMemory,
}


def create_long_horizon_memory(
    config: Dict[str, Any] | None = None,
) -> LongHorizonMemoryProtocol:
    """Create a long-horizon memory instance from config.

    Supported backends: ``rule`` (default).
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "rule")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown long_horizon_memory backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend]()
