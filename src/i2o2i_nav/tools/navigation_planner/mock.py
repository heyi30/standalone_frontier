"""Mock backend for navigation planning — returns hardcoded routes for testing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .base import (
    NavigationPlannerProtocol,
    NavigationResult,
    NavigationRoute,
    RouteStep,
)


class MockNavigationPlanner(NavigationPlannerProtocol):
    """Mock navigation planner that returns preset route data.

    Useful for testing and development without calling external APIs.
    """

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})
        self.backend_name = "mock"
        self._mock_routes: List[NavigationRoute] = self._build_mock_routes()

    @staticmethod
    def _build_mock_routes() -> List[NavigationRoute]:
        return [
            NavigationRoute(
                origin="mock_origin",
                destination="mock_destination",
                distance_m=500.0,
                duration_sec=360.0,
                steps=[
                    RouteStep(
                        instruction="沿测试路向北步行200米",
                        road_name="测试路",
                        distance_m=200.0,
                        duration_sec=144.0,
                        orientation="北",
                        polyline="",
                    ),
                    RouteStep(
                        instruction="右转进入示例街向东步行300米",
                        road_name="示例街",
                        distance_m=300.0,
                        duration_sec=216.0,
                        orientation="东",
                        polyline="",
                    ),
                ],
                polyline="",
                mode="walking",
            ),
            NavigationRoute(
                origin="mock_origin",
                destination="mock_destination",
                distance_m=550.0,
                duration_sec=420.0,
                steps=[
                    RouteStep(
                        instruction="沿另一条路向南步行550米",
                        road_name="另一条路",
                        distance_m=550.0,
                        duration_sec=420.0,
                        orientation="南",
                        polyline="",
                    ),
                ],
                polyline="",
                mode="walking",
            ),
        ]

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
        # Inject the actual origin/destination into mock routes
        routes = [
            NavigationRoute(
                origin=origin,
                destination=destination,
                distance_m=r.distance_m,
                duration_sec=r.duration_sec,
                steps=r.steps,
                polyline=r.polyline,
                mode=mode,
            )
            for r in self._mock_routes
        ]

        map_image: Optional[np.ndarray] = None
        if output_map_image:
            # Create a simple placeholder image
            map_image = np.full(
                (400, 600, 3), fill_value=240, dtype=np.uint8
            )
            # Draw a horizontal line to represent a route
            map_image[190:210, 50:550] = [120, 120, 120]
            # Mark start (green) and end (red)
            map_image[185:215, 45:60] = [0, 200, 0]
            map_image[185:215, 540:555] = [0, 0, 200]

        return NavigationResult(
            query={
                "origin": origin,
                "destination": destination,
                "mode": mode,
                "city": city,
            },
            routes=routes,
            map_image=map_image,
            backend=self.backend_name,
        )
