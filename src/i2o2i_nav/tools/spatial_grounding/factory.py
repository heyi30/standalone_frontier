"""Factory for spatial grounding backends."""

from __future__ import annotations

from typing import Any, Dict

from .base import SpatialGroundingProtocol
from .hybrid import HybridSpatialGrounding
from .llm import LLMSpatialGrounding
from .rule import RuleSpatialGrounding


_BACKENDS = {
    "rule": RuleSpatialGrounding,
    "llm": LLMSpatialGrounding,
    "hybrid": HybridSpatialGrounding,
}


def create_spatial_grounding(
    config: Dict[str, Any] | None = None,
) -> SpatialGroundingProtocol:
    """Create a spatial grounding instance from config.

    Supported backends: ``rule`` (default), ``llm``, ``hybrid``.
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "rule")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown spatial_grounding backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend](cfg)
