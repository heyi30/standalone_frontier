"""Route / trajectory utilities for outdoor route following."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_amap_route(path_value: Optional[str]) -> Dict[str, Any]:
    """Load an AMap-like route JSON and extract subgoals.

    Supports both the current route schema and older route JSON fields.
    """
    if not path_value:
        return {}
    path = Path(path_value)
    raw = json.loads(path.read_text(encoding="utf-8"))
    route = raw.get("route") or {}
    d2d_route = raw.get("d2d_route") or {}

    origin = route.get("origin_world") or d2d_route.get("start_world")
    dest = route.get("destination_world") or d2d_route.get("goal_world")
    reference = d2d_route.get("dense_polyline_world") or _points_from_route_steps(route)
    subgoals = d2d_route.get("subgoals_world") or _points_from_route_steps(route)

    if dest is not None and subgoals:
        last = subgoals[-1]
        if (
            abs(float(last[0]) - float(dest[0])) > 1e-3
            or abs(float(last[1]) - float(dest[1])) > 1e-3
        ):
            subgoals.append([float(dest[0]), float(dest[1])])

    return {
        "path": str(path),
        "origin_world": origin,
        "destination_world": dest,
        "reference_path": reference,
        "subgoals_world": subgoals,
    }


def _points_from_route_steps(route: Dict[str, Any]) -> List[List[float]]:
    points: List[List[float]] = []
    for route_path in route.get("paths") or []:
        for step in route_path.get("steps") or []:
            for p in step.get("polyline_world") or []:
                if not points or points[-1] != p:
                    points.append([float(p[0]), float(p[1])])
    return points
