"""Tests for navigation planner (mock and trajectory backends)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from i2o2i_nav.tools.navigation_planner import (
    NavigationPlannerProtocol,
    NavigationResult,
    NavigationRoute,
    RouteStep,
    create_navigation_planner,
    subgoals_as_waypoints,
)


class TestCreateNavigationPlanner:
    def test_default_backend_is_mock(self) -> None:
        planner = create_navigation_planner()
        assert planner.backend_name == "mock"

    def test_explicit_mock_backend(self) -> None:
        planner = create_navigation_planner({"backend": "mock"})
        assert planner.backend_name == "mock"

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown navigation_planner backend"):
            create_navigation_planner({"backend": "nonexistent"})


class TestMockNavigationPlanner:
    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        self.planner = create_navigation_planner({"backend": "mock"})

    def test_plan_returns_result(self) -> None:
        result = self.planner.plan("origin_addr", "dest_addr", mode="walking")
        assert isinstance(result, NavigationResult)
        assert result.ok
        assert result.backend == "mock"
        assert result.error is None

    def test_plan_has_routes(self) -> None:
        result = self.planner.plan("origin", "dest")
        assert len(result.routes) == 2
        assert result.best_route is result.routes[0]

    def test_plan_injects_origin_destination(self) -> None:
        result = self.planner.plan("起点", "终点")
        for route in result.routes:
            assert route.origin == "起点"
            assert route.destination == "终点"

    def test_plan_respects_mode(self) -> None:
        result = self.planner.plan("a", "b", mode="driving")
        for route in result.routes:
            assert route.mode == "driving"

    def test_plan_routes_have_steps(self) -> None:
        result = self.planner.plan("a", "b")
        route = result.best_route
        assert route is not None
        assert len(route.steps) > 0
        step = route.steps[0]
        assert step.instruction
        assert step.road_name
        assert step.distance_m > 0
        assert step.duration_sec > 0

    def test_plan_outputs_map_image(self) -> None:
        result = self.planner.plan("a", "b", output_map_image=True)
        assert result.map_image is not None
        assert isinstance(result.map_image, np.ndarray)
        assert result.map_image.shape == (400, 600, 3)

    def test_plan_suppress_map_image(self) -> None:
        result = self.planner.plan("a", "b", output_map_image=False)
        assert result.map_image is None

    def test_plan_query_metadata(self) -> None:
        result = self.planner.plan("orig", "dest", mode="transit", city="beijing")
        assert result.query["origin"] == "orig"
        assert result.query["destination"] == "dest"
        assert result.query["mode"] == "transit"
        assert result.query["city"] == "beijing"

    def test_routes_have_reasonable_values(self) -> None:
        result = self.planner.plan("a", "b")
        for route in result.routes:
            assert route.distance_m > 0
            assert route.duration_sec > 0
            assert route.mode in ("walking", "driving", "transit", "cycling")


class TestRouteStepDataclass:
    def test_defaults(self) -> None:
        step = RouteStep(instruction="go", road_name="r", distance_m=10.0, duration_sec=5.0)
        assert step.orientation == ""
        assert step.polyline == ""


class TestNavigationRouteDataclass:
    def test_defaults(self) -> None:
        route = NavigationRoute(origin="a", destination="b", distance_m=100.0, duration_sec=60.0)
        assert route.steps == []
        assert route.polyline == ""
        assert route.mode == "walking"
        assert route.toll_m == 0.0
        assert route.taxi_cost_yuan == 0.0


class TestNavigationResultDataclass:
    def test_ok_when_routes_present_and_no_error(self) -> None:
        result = NavigationResult(
            query={},
            routes=[NavigationRoute(origin="a", destination="b", distance_m=1.0, duration_sec=1.0)],
            backend="mock",
        )
        assert result.ok

    def test_not_ok_when_error(self) -> None:
        result = NavigationResult(query={}, backend="mock", error="fail")
        assert not result.ok

    def test_not_ok_when_empty_routes(self) -> None:
        result = NavigationResult(query={}, routes=[], backend="mock")
        assert not result.ok

    def test_best_route_returns_first(self) -> None:
        r1 = NavigationRoute(origin="a", destination="b", distance_m=10.0, duration_sec=10.0)
        r2 = NavigationRoute(origin="a", destination="b", distance_m=20.0, duration_sec=20.0)
        result = NavigationResult(query={}, routes=[r1, r2], backend="mock")
        assert result.best_route is r1

    def test_best_route_none_when_empty(self) -> None:
        result = NavigationResult(query={}, routes=[], backend="mock")
        assert result.best_route is None


# ── trajectory backend ──────────────────────────────────────────────────


def _make_trajectory_json() -> dict:
    """Return a minimal Amap-like trajectory JSON for testing."""
    return {
        "status": "1",
        "info": "OK",
        "infocode": "10000",
        "count": "1",
        "metadata": {
            "schema": "amap_like_route_v1",
            "coordinate_frame": "i2o2i_meters",
            "scene_id": "test_scene",
            "route_id": "test_route",
            "speed_mps": 1.0,
            "source_file": "test_traj.json",
        },
        "route": {
            "origin": "0.0,0.0",
            "destination": "30.0,40.0",
            "origin_world": [0.0, 0.0, 0.0],
            "destination_world": [30.0, 40.0, 0.0],
            "taxi_cost": "0",
            "paths": [
                {
                    "path_id": "test_route",
                    "distance": 50.0,
                    "duration": 42.0,
                    "strategy": "simulated_pedestrian_route",
                    "steps": [
                        {
                            "step_index": 0,
                            "instruction": "Go north 30m",
                            "orientation": "North",
                            "road": "test_road_01",
                            "distance": 30.0,
                            "duration": 25.0,
                            "polyline": "0.0,0.0;0.0,30.0",
                            "polyline_world": [[0.0, 0.0], [0.0, 30.0]],
                        },
                        {
                            "step_index": 1,
                            "instruction": "Turn right and go east 40m",
                            "orientation": "East",
                            "road": "test_road_02",
                            "distance": 40.0,
                            "duration": 17.0,
                            "polyline": "0.0,30.0;30.0,30.0;40.0,30.0",
                            "polyline_world": [[0.0, 30.0], [30.0, 30.0], [40.0, 30.0]],
                        },
                    ],
                }
            ],
        },
        "d2d_route": {
            "route_id": "test_route",
            "scene_id": "test_scene",
            "start_world": [0.0, 0.0],
            "goal_world": [30.0, 40.0],
            "route_polyline_world": [[0.0, 0.0], [0.0, 30.0], [30.0, 40.0]],
            "dense_polyline_world": [[0.0, 0.0], [0.0, 10.0], [0.0, 20.0], [0.0, 30.0], [30.0, 40.0]],
            "subgoals_world": [[0.0, 0.0], [10.0, 25.0], [20.0, 35.0], [30.0, 40.0]],
            "length_m": 50.0,
            "difficulty": "easy",
        },
    }


@pytest.fixture
def trajectory_json_path() -> str:
    """Write a temporary trajectory JSON file and return its path."""
    data = _make_trajectory_json()
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f)
        return f.name


class TestTrajectoryNavigationPlanner:
    def test_loads_from_json(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        assert result.ok
        assert result.backend == "trajectory"
        assert len(result.routes) == 1

    def test_route_fields(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        route = result.best_route
        assert route is not None
        assert route.origin == "0.0,0.0"
        assert route.destination == "30.0,40.0"
        assert route.distance_m == 50.0
        assert route.duration_sec == 42.0

    def test_steps_parsed(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        route = result.best_route
        assert route is not None
        assert len(route.steps) == 2
        assert route.steps[0].instruction == "Go north 30m"
        assert route.steps[0].road_name == "test_road_01"
        assert route.steps[0].distance_m == 30.0
        assert route.steps[1].orientation == "East"
        assert route.steps[1].polyline == "0.0,30.0;30.0,30.0;40.0,30.0"

    def test_metadata(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        assert result.metadata["coordinate_frame"] == "i2o2i_meters"
        assert result.metadata["scene_id"] == "test_scene"
        assert result.metadata["route_id"] == "test_route"
        assert result.metadata["length_m"] == 50.0
        assert result.metadata["difficulty"] == "easy"

    def test_subgoals_world(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        subgoals = result.metadata["subgoals_world"]
        assert len(subgoals) == 4
        assert subgoals[0] == [0.0, 0.0]
        assert subgoals[-1] == [30.0, 40.0]

    def test_dense_polyline(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        dense = result.metadata["dense_polyline_world"]
        assert len(dense) == 5

    def test_map_image_is_none(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        result = planner.plan()
        assert result.map_image is None

    def test_file_not_found(self) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": "/nonexistent/path.json",
        })
        result = planner.plan()
        assert not result.ok
        assert result.error is not None
        assert "nonexistent" in result.error

    def test_cache_reuses_data(self, trajectory_json_path: str) -> None:
        planner = create_navigation_planner({
            "backend": "trajectory",
            "json_path": trajectory_json_path,
        })
        r1 = planner.plan()
        r2 = planner.plan()
        assert r1.best_route is not None
        assert r2.best_route is not None
        assert r1.best_route.distance_m == r2.best_route.distance_m


class TestSubgoalsAsWaypoints:
    def test_list_format(self) -> None:
        subgoals = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        result = subgoals_as_waypoints(subgoals)
        assert len(result) == 3
        assert result[0] == {"x": 1.0, "y": 2.0}
        assert result[-1] == {"x": 5.0, "y": 6.0}

    def test_dict_format(self) -> None:
        subgoals = [{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}]
        result = subgoals_as_waypoints(subgoals)
        assert len(result) == 2
        assert result[0] == {"x": 1.0, "y": 2.0}

    def test_empty_list(self) -> None:
        assert subgoals_as_waypoints([]) == []

    def test_mixed_formats(self) -> None:
        subgoals = [[1.0, 2.0], {"x": 3.0, "y": 4.0}]
        result = subgoals_as_waypoints(subgoals)
        assert len(result) == 2
        assert result[0] == {"x": 1.0, "y": 2.0}
        assert result[1] == {"x": 3.0, "y": 4.0}
