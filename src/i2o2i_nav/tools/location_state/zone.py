"""Social-zone based location-state estimator.

Reads polygon annotations (e.g. ``chagee_social.json``) and determines the
agent's current area (indoor/outdoor/etc.) from its 2D pose. This lets the
workflow and VLN adapters hide exact pose information when the agent is inside
an indoor zone.

This module is intentionally self-contained and does **not** import from
``i2o2i_nav.recording.evaluater`` so that location-state estimation can evolve
independently from evaluation utilities.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from i2o2i_nav.common.types import (
    BuildingState,
    DomainState,
    LocationState,
    Observation,
    WorkflowPhase,
)
from .base import LocationStateEstimatorProtocol


@dataclass(frozen=True)
class SocialZone:
    """A socially annotated polygonal region."""

    location: str
    social_score: float
    polygon: List[Tuple[float, float]]


def point_in_polygon(x: float, y: float, polygon: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting test for a 2D point inside a polygon.

    Args:
        x: X coordinate of the point.
        y: Y coordinate of the point.
        polygon: List of ``(x, y)`` vertices defining a closed polygon.

    Returns:
        ``True`` if the point is inside the polygon (edges included).
    """
    inside = False
    n = len(polygon)
    if n == 0:
        return False

    x1, y1 = polygon[-1]
    for x2, y2 in polygon:
        # Check whether the edge straddles the horizontal ray at y.
        if ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
        ):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def load_social_zones(path: Union[str, Path]) -> List[SocialZone]:
    """Load social zone polygons from a JSON file.

    The expected JSON format is a list of objects with fields:
    ``location`` (str), ``social_score`` (float), ``point`` (list of [x, y]).
    The ``edge`` field is ignored; vertices are taken from ``point``.

    Args:
        path: Path to the social zones JSON file.

    Returns:
        A list of :class:`SocialZone` instances.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"social zone file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    zones: List[SocialZone] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        points = item.get("point", [])
        polygon = [(float(p[0]), float(p[1])) for p in points if len(p) >= 2]
        if len(polygon) < 3:
            continue
        zones.append(
            SocialZone(
                location=str(item.get("location", "unknown")),
                social_score=float(item.get("social_score", 0.0)),
                polygon=polygon,
            )
        )
    return zones


class SocialZoneLocationStateEstimator(LocationStateEstimatorProtocol):
    """Estimate location state by looking up the current pose in social zones.

    Args:
        config: Must contain ``social_json_path`` (absolute or project-relative).
            Optional keys: ``default_location`` (``"outdoor"``),
            ``default_social_score`` (``0.0``).
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config or {})
        social_path = self.config.get("social_json_path", "dataset/chagee/chagee_social.json")
        self.zones: List[SocialZone] = load_social_zones(Path(social_path))
        self.default_location = str(self.config.get("default_location", "outdoor"))
        self.default_social_score = float(self.config.get("default_social_score", 0.0))

    def estimate(
        self,
        observation: Observation,
        sim_region: Optional[Dict[str, Any]] = None,
        current_phase: Optional[WorkflowPhase] = None,
    ) -> LocationState:
        """Return a :class:`LocationState` inferred from the social zone at the pose."""
        x, y = float(observation.pose.x), float(observation.pose.y)
        zone = self.query_zone(x, y)
        location = zone.location if zone is not None else self.default_location

        try:
            domain_state = DomainState(location)
        except ValueError:
            domain_state = DomainState.UNKNOWN

        return LocationState(
            domain_state=domain_state,
            building_state=BuildingState.UNKNOWN,
            floor_state=str(sim_region.get("floor", "unknown")) if sim_region else "unknown",
            place_state="unknown",
            workflow_phase=current_phase or WorkflowPhase.EXIT_NAV,
            confidence=0.9 if zone is not None else 0.3,
            evidence={
                "pose": observation.pose.to_dict(),
                "zone": self._zone_to_evidence(zone),
                "source": "social_zone",
            },
        )

    def query_zone(self, x: float, y: float) -> Optional[SocialZone]:
        """Return the first social zone containing ``(x, y)``, or ``None``."""
        for zone in self.zones:
            if point_in_polygon(x, y, zone.polygon):
                return zone
        return None

    def is_indoor(self, x: float, y: float) -> bool:
        """Return ``True`` if ``(x, y)`` lies inside any zone marked ``indoor``."""
        zone = self.query_zone(x, y)
        return zone is not None and zone.location == "indoor"

    def location_at(self, x: float, y: float) -> str:
        """Return the location label (``indoor`` / ``outdoor`` / ...) at ``(x, y)``."""
        zone = self.query_zone(x, y)
        return zone.location if zone is not None else self.default_location

    def social_score_at(self, x: float, y: float) -> float:
        """Return the social score of the zone at ``(x, y)``."""
        zone = self.query_zone(x, y)
        return zone.social_score if zone is not None else self.default_social_score

    def _zone_to_evidence(self, zone: Optional[SocialZone]) -> Optional[Dict[str, Any]]:
        if zone is None:
            return None
        return {
            "location": zone.location,
            "social_score": zone.social_score,
            "polygon": zone.polygon,
        }
