"""Base protocol and data types for navigation route planning."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class RouteStep:
    """A single step in a navigation route."""

    instruction: str  # e.g. "沿中关村大街向北步行200米"
    road_name: str
    distance_m: float
    duration_sec: float
    orientation: str = ""  # e.g. "北", "东", "西南"
    polyline: str = ""  # encoded polyline for this step


@dataclass
class NavigationRoute:
    """A complete navigation route between origin and destination."""

    origin: str  # address or "lng,lat"
    destination: str
    distance_m: float
    duration_sec: float
    steps: List[RouteStep] = field(default_factory=list)
    polyline: str = ""  # overall encoded polyline
    mode: str = "walking"  # walking / driving / transit / cycling
    toll_m: float = 0.0  # toll distance (driving mode)
    taxi_cost_yuan: float = 0.0  # estimated taxi fare


@dataclass
class NavigationResult:
    """Result of a navigation route planning query."""

    query: Dict[str, Any]  # {origin, destination, mode, city}
    routes: List[NavigationRoute] = field(default_factory=list)
    map_image: Optional[np.ndarray] = None  # static map image (H x W x 3 BGR)
    metadata: Dict[str, Any] = field(default_factory=dict)  # backend-specific extras
    backend: str = "unknown"
    error: Optional[str] = None

    @property
    def best_route(self) -> Optional[NavigationRoute]:
        """Return the first (recommended) route, or None."""
        return self.routes[0] if self.routes else None

    @property
    def ok(self) -> bool:
        return self.error is None and len(self.routes) > 0


class NavigationPlannerProtocol(ABC):
    """Plan navigation routes between two locations.

    Implementations may use different backend services (Amap, Baidu Maps,
    Google Maps, etc.).
    """

    @abstractmethod
    def plan(
        self,
        origin: str,
        destination: str,
        *,
        mode: str = "walking",
        city: Optional[str] = None,
        output_map_image: bool = True,
        origin_city: Optional[str] = None,
        destination_city: Optional[str] = None,
    ) -> NavigationResult:
        """Plan a route from *origin* to *destination*.

        Args:
            origin: Start location — address string or ``"lng,lat"``.
            destination: End location — address string or ``"lng,lat"``.
            mode: Travel mode: ``walking``, ``driving``, ``transit``, ``cycling``.
            city: Optional city hint for both origin and destination geocoding.
            output_map_image: If True, include a static map image in the result.
            origin_city: Optional city hint for origin only (overrides ``city``).
            destination_city: Optional city hint for destination only.

        Returns:
            NavigationResult with routes, optional map image, and metadata.
        """
        raise NotImplementedError
