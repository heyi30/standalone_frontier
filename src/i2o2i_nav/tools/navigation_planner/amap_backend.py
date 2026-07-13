"""Amap (高德地图) navigation planner backend.

API documentation: https://lbs.amap.com/api/webservice/summary/

Environment variables:
    AMAP_API_KEY — required; register at https://lbs.amap.com/
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import numpy as np
import requests

from i2o2i_nav.common.logging import get_logger
from .base import (
    NavigationPlannerProtocol,
    NavigationResult,
    NavigationRoute,
    RouteStep,
)

logger = get_logger("tools.navigation_planner.amap")

# ── Amap API endpoints ──────────────────────────────────────────────────
_AMAP_BASE = "https://restapi.amap.com/v3"
_GEOCODE_URL = f"{_AMAP_BASE}/geocode/geo"
_DIRECTION_URLS = {
    "walking": f"{_AMAP_BASE}/direction/walking",
    "driving": f"{_AMAP_BASE}/direction/driving",
    "transit": f"{_AMAP_BASE}/direction/transit/integrated",
    "cycling": f"{_AMAP_BASE}/direction/bicycling",  # note: "bicycling"
}
_STATICMAP_URL = f"{_AMAP_BASE}/staticmap"

# ── Helpers ─────────────────────────────────────────────────────────────


def _is_coordinate(text: str) -> bool:
    """Return True if *text* looks like ``"lng,lat"``."""
    parts = text.strip().split(",")
    if len(parts) != 2:
        return False
    try:
        float(parts[0])
        float(parts[1])
        return True
    except ValueError:
        return False


def _parse_lnglat(text: str) -> Tuple[float, float]:
    """Parse ``"lng,lat"`` into (lng, lat) floats."""
    parts = text.strip().split(",")
    return float(parts[0]), float(parts[1])


def _decode_polyline(encoded: str) -> List[Tuple[float, float]]:
    """Decode Amap's encoded polyline into a list of (lng, lat) pairs.

    Amap polyline encoding is a variant of Google's: each coordinate is
    encoded as a signed delta relative to the previous coordinate, base-64.
    """
    if not encoded:
        return []
    # Remove leading/trailing semicolons and split
    coords_str = encoded.strip(";").split(";")
    result: List[Tuple[float, float]] = []
    prev_lng, prev_lat = 0.0, 0.0
    for token in coords_str:
        if not token:
            continue
        parts = token.split(",")
        if len(parts) < 2:
            continue
        try:
            dlng = float(parts[0])
            dlat = float(parts[1])
        except ValueError:
            continue
        lng = prev_lng + dlng
        lat = prev_lat + dlat
        result.append((lng, lat))
        prev_lng, prev_lat = lng, lat
    return result


def _decode_polyline_amap_v2(encoded: str) -> List[Tuple[float, float]]:
    """Decode Amap's polyline v2 encoding.

    Some Amap API versions return a compressed JSON array string like
    ``[[lng,lat],[lng,lat],...]`` instead of the delta-encoded format.
    """
    import json

    if not encoded:
        return []
    try:
        arr = json.loads(encoded)
        if isinstance(arr, list) and len(arr) > 0:
            points = []
            for item in arr:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    points.append((float(item[0]), float(item[1])))
            if points:
                return points
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return _decode_polyline(encoded)


# ── Backend ──────────────────────────────────────────────────────────────


class AmapNavigationPlanner(NavigationPlannerProtocol):
    """Navigation route planner backed by Amap (高德地图) Web API."""

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self._api_key = str(
            cfg.get("api_key")
            or os.environ.get("AMAP_API_KEY", "")
        )
        if not self._api_key:
            logger.warning(
                "AMAP_API_KEY not set — AmapNavigationPlanner will fail on plan() calls. "
                "Set the environment variable or pass api_key in config."
            )
        self._timeout = float(cfg.get("timeout_sec", 30.0))
        self._map_width = int(cfg.get("map_width", 600))
        self._map_height = int(cfg.get("map_height", 400))
        self._map_zoom = int(cfg.get("map_zoom", 14))
        self._driving_strategy = int(cfg.get("driving_strategy", 0))  # 0=fastest
        self.backend_name = "amap"

    # ── public API ───────────────────────────────────────────────────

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
        query = {
            "origin": origin,
            "destination": destination,
            "mode": mode,
            "city": city,
            "origin_city": origin_city,
            "destination_city": destination_city,
        }
        if not self._api_key:
            return NavigationResult(
                query=query,
                backend=self.backend_name,
                error="AMAP_API_KEY not configured",
            )

        mode = mode if mode in _DIRECTION_URLS else "walking"

        # 1. Geocode origin and destination if they are addresses
        ocity = origin_city or city
        dcity = destination_city or city
        origin_lnglat = self._resolve_location(origin, ocity)
        destination_lnglat = self._resolve_location(destination, dcity)

        if origin_lnglat is None:
            return NavigationResult(
                query=query,
                backend=self.backend_name,
                error=f"Failed to geocode origin: {origin}",
            )
        if destination_lnglat is None:
            return NavigationResult(
                query=query,
                backend=self.backend_name,
                error=f"Failed to geocode destination: {destination}",
            )

        # 2. Plan route
        routes = self._plan_route(
            origin_lnglat, destination_lnglat, mode, city
        )
        if not routes:
            return NavigationResult(
                query=query,
                backend=self.backend_name,
                error="No route found",
            )

        # 3. Generate static map image
        map_image: Optional[np.ndarray] = None
        if output_map_image:
            map_image = self._fetch_static_map(
                origin_lnglat,
                destination_lnglat,
                routes[0].polyline,
            )

        return NavigationResult(
            query=query,
            routes=routes,
            map_image=map_image,
            backend=self.backend_name,
        )

    # ── internal ─────────────────────────────────────────────────────

    def _resolve_location(
        self, text: str, city: Optional[str] = None
    ) -> Optional[str]:
        """Resolve *text* to ``"lng,lat"``, geocoding if necessary."""
        if _is_coordinate(text):
            return text.strip()
        return self._geocode(text, city=city)

    def _geocode(
        self, address: str, city: Optional[str] = None
    ) -> Optional[str]:
        """Convert an address to ``"lng,lat"`` via Amap geocoding API."""
        params: Dict[str, Any] = {
            "key": self._api_key,
            "address": address,
        }
        if city:
            params["city"] = city

        try:
            resp = requests.get(
                _GEOCODE_URL, params=params, timeout=self._timeout
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Amap geocode failed: %s", exc)
            return None

        if data.get("status") != "1":
            logger.warning(
                "Amap geocode error: %s — %s",
                data.get("infocode"),
                data.get("info"),
            )
            return None

        geocodes = data.get("geocodes") or []
        if not geocodes:
            logger.warning("Amap geocode: no results for '%s'", address)
            return None

        location = geocodes[0].get("location")
        return str(location) if location else None

    def _plan_route(
        self,
        origin_lnglat: str,
        destination_lnglat: str,
        mode: str,
        city: Optional[str] = None,
    ) -> List[NavigationRoute]:
        """Call Amap direction API and return parsed routes."""
        url = _DIRECTION_URLS.get(mode, _DIRECTION_URLS["walking"])
        params: Dict[str, Any] = {
            "key": self._api_key,
            "origin": origin_lnglat,
            "destination": destination_lnglat,
            "extensions": "all",
            "show_fields": "polyline",
        }
        if mode == "driving":
            params["strategy"] = str(self._driving_strategy)
        if mode == "transit" and city:
            params["city"] = city

        try:
            resp = requests.get(url, params=params, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Amap direction failed: %s", exc)
            return []

        if data.get("status") != "1":
            logger.warning(
                "Amap direction error: %s — %s",
                data.get("infocode"),
                data.get("info"),
            )
            return []

        route_data = data.get("route", {})
        paths = route_data.get("paths") or []
        if not paths:
            return []

        # Resolve readable origin/destination
        origin_addr = route_data.get("origin", origin_lnglat)
        destination_addr = route_data.get("destination", destination_lnglat)

        routes: List[NavigationRoute] = []
        for path in paths:
            steps: List[RouteStep] = []
            raw_steps = path.get("steps") or []
            for s in raw_steps:
                steps.append(
                    RouteStep(
                        instruction=str(s.get("instruction", "")),
                        road_name=str(s.get("road", "")),
                        distance_m=float(s.get("distance", 0)),
                        duration_sec=float(s.get("duration", 0)),
                        orientation=str(s.get("orientation", "")),
                        polyline=str(s.get("polyline", "")),
                    )
                )

            routes.append(
                NavigationRoute(
                    origin=origin_addr,
                    destination=destination_addr,
                    distance_m=float(path.get("distance", 0)),
                    duration_sec=float(path.get("duration", 0)),
                    steps=steps,
                    polyline=str(path.get("polyline", "")),
                    mode=mode,
                    toll_m=float(path.get("toll_distance", 0)),
                    taxi_cost_yuan=float(path.get("taxi_cost", 0)),
                )
            )

        return routes

    def _fetch_static_map(
        self,
        origin_lnglat: str,
        destination_lnglat: str,
        route_polyline: str,
    ) -> Optional[np.ndarray]:
        """Fetch a static map image from Amap and overlay the route line.

        Returns a BGR numpy array (H x W x 3) or None on failure.
        """
        # Compute bounding box from route polyline
        points = _decode_polyline_amap_v2(route_polyline)
        all_points = [
            _parse_lnglat(origin_lnglat),
            _parse_lnglat(destination_lnglat),
        ] + points
        lngs = [p[0] for p in all_points]
        lats = [p[1] for p in all_points]
        min_lng, max_lng = min(lngs), max(lngs)
        min_lat, max_lat = min(lats), max(lats)

        # Expand slightly
        pad_lng = max(0.002, (max_lng - min_lng) * 0.15)
        pad_lat = max(0.002, (max_lat - min_lat) * 0.15)
        center_lng = (min_lng + max_lng) / 2.0
        center_lat = (min_lat + max_lat) / 2.0

        # Auto-zoom based on span
        span_lng = max_lng - min_lng + 2 * pad_lng
        span_lat = max_lat - min_lat + 2 * pad_lat
        auto_zoom = self._estimate_zoom(span_lng, span_lat)

        params: Dict[str, Any] = {
            "key": self._api_key,
            "location": f"{center_lng},{center_lat}",
            "zoom": min(auto_zoom, self._map_zoom),
            "size": f"{self._map_width}*{self._map_height}",
            "scale": 2,
            "markers": f"start,,:0x00AA00_A,{origin_lnglat}|end,,:0xCC0000_B,{destination_lnglat}",
        }

        try:
            resp = requests.get(
                _STATICMAP_URL, params=params, timeout=self._timeout
            )
            resp.raise_for_status()
            img_bytes = np.frombuffer(resp.content, dtype=np.uint8)
            import cv2

            img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            if img is None:
                return None

            # Overlay route polyline
            if points:
                img = self._draw_polyline_on_map(
                    img,
                    points,
                    center_lng,
                    center_lat,
                    auto_zoom,
                )

            return img
        except Exception as exc:
            logger.warning("Amap staticmap failed: %s", exc)
            return None

    def _draw_polyline_on_map(
        self,
        img: np.ndarray,
        points: List[Tuple[float, float]],
        center_lng: float,
        center_lat: float,
        zoom: int,
    ) -> np.ndarray:
        """Draw a polyline on the static map image using Mercator projection."""
        import cv2

        h, w = img.shape[:2]
        px_pts = [
            self._lnglat_to_pixel(
                lng, lat, center_lng, center_lat, zoom, w, h
            )
            for lng, lat in points
        ]
        px_pts = [(x, y) for x, y in px_pts if 0 <= x < w and 0 <= y < h]
        if len(px_pts) < 2:
            return img

        overlay = img.copy()
        for i in range(len(px_pts) - 1):
            cv2.line(
                overlay,
                px_pts[i],
                px_pts[i + 1],
                color=(0, 120, 255),
                thickness=3,
                lineType=cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, dst=img)
        return img

    @staticmethod
    def _lnglat_to_pixel(
        lng: float,
        lat: float,
        center_lng: float,
        center_lat: float,
        zoom: int,
        map_w: int,
        map_h: int,
    ) -> Tuple[int, int]:
        """Convert (lng, lat) to pixel (x, y) using Web Mercator projection."""
        # Web Mercator tile math
        def _lng_to_x(lon: float, z: int) -> float:
            return (lon + 180.0) / 360.0 * (256 << z)

        def _lat_to_y(lat_: float, z: int) -> float:
            lat_rad = math.radians(max(-85.0511, min(85.0511, lat_)))
            sin_lat = math.sin(lat_rad)
            return (
                (1.0 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / math.pi)
                / 2.0
                * (256 << z)
            )

        cx = _lng_to_x(center_lng, zoom)
        cy = _lat_to_y(center_lat, zoom)
        px = _lng_to_x(lng, zoom)
        py = _lat_to_y(lat, zoom)
        x = int(map_w / 2 + (px - cx))
        y = int(map_h / 2 + (py - cy))
        return x, y

    @staticmethod
    def _estimate_zoom(span_lng: float, span_lat: float) -> int:
        """Estimate a zoom level that fits the given lng/lat span."""
        max_span = max(span_lng, span_lat)
        if max_span <= 0:
            return 15
        # At zoom z, 256 pixels ≈ 360/2^z degrees
        # We want the span to be ~60% of the map width
        for z in range(18, 3, -1):
            deg_per_pixel = 360.0 / (256 << z)
            span_pixels = max_span / deg_per_pixel
            if span_pixels < 400 * 0.6:
                return z
        return 5
