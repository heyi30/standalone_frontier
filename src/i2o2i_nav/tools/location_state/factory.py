"""Factory for location-state estimators."""

from __future__ import annotations

from typing import Any, Dict

from .base import LocationStateEstimatorProtocol
from .hybrid import HybridLocationStateEstimator
from .llm import LLMLocationStateEstimator
from .rule import RuleLocationStateEstimator
from .zone import SocialZoneLocationStateEstimator


_BACKENDS = {
    "rule": RuleLocationStateEstimator,
    "llm": LLMLocationStateEstimator,
    "hybrid": HybridLocationStateEstimator,
    "zone": SocialZoneLocationStateEstimator,
    "social_zone": SocialZoneLocationStateEstimator,
}


def create_location_state_estimator(
    config: Dict[str, Any],
) -> LocationStateEstimatorProtocol:
    """Create a location-state estimator from config.

    Supported backends: ``rule`` (default), ``llm``, ``hybrid``.
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "rule")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown location_state_estimator backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend](cfg)
