"""Factory for navigation planner backends."""

from __future__ import annotations

from typing import Any, Dict

from .base import NavigationPlannerProtocol
from .mock import MockNavigationPlanner
from .amap_backend import AmapNavigationPlanner
from .trajectory_backend import TrajectoryNavigationPlanner

_BACKENDS: Dict[str, Any] = {
    "mock": MockNavigationPlanner,
    "amap": AmapNavigationPlanner,
    "trajectory": TrajectoryNavigationPlanner,
}


def create_navigation_planner(
    config: Dict[str, Any] | None = None,
) -> NavigationPlannerProtocol:
    """Create a navigation planner instance from config.

    Supported backends: ``mock`` (default), ``amap``.

    Config keys (amap backend):
        api_key: Amap Web API key (falls back to ``AMAP_API_KEY`` env var).
        timeout_sec: HTTP timeout in seconds (default 30).
        map_width, map_height: Static map image size in pixels.
        map_zoom: Static map zoom level (default 14).
        driving_strategy: Amap driving route strategy (default 0 = fastest).
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "mock")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown navigation_planner backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend](cfg)
