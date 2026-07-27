"""Local trajectory lookup skill."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from i2o2i_nav.common.types import Pose, SkillRequest, SkillResponse
from i2o2i_nav.skills.base import BaseSkill


DEFAULT_TRAJECTORY_DIR = Path(__file__).resolve().parents[1] / "trajectories"

_START_KEYS = ("start", "origin", "source", "start_name", "origin_name", "source_name")
_END_KEYS = ("end", "destination", "target", "end_name", "destination_name", "target_name")
_FILENAME_SEPARATORS = ("__", "_to_", "-to-", "->", "到")


@dataclass(frozen=True)
class TrajectoryRecord:
    start: str
    end: str
    route: List[Tuple[float, float]]
    origin_world: List[float]
    destination_world: List[float]
    path: Path


def _normalize_name(value: str) -> str:
    return value.strip().casefold()


def _first_string(data: Dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        for key in keys:
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _names_from_filename(path: Path) -> tuple[str, str]:
    stem = path.stem
    for separator in _FILENAME_SEPARATORS:
        if separator in stem:
            start, end = stem.split(separator, 1)
            if start.strip() and end.strip():
                return start.strip(), end.strip()
    return "", ""


def _load_route(value: Any, path: Path) -> List[Tuple[float, float]]:
    if not isinstance(value, list):
        raise ValueError(f"{path} missing list field: route")
    route: List[Tuple[float, float]] = []
    for idx, point in enumerate(value):
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise ValueError(f"{path} route[{idx}] must contain at least x,y")
        route.append((float(point[0]), float(point[1])))
    return route


def _load_world_point(value: Any, path: Path, field_name: str) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"{path} missing list field: {field_name}")
    return [float(v) for v in value]


def _pose_plan(route: List[Tuple[float, float]]) -> List[Pose]:
    if not route:
        return []
    poses: List[Pose] = []
    for idx, (x, y) in enumerate(route):
        if idx < len(route) - 1:
            nx, ny = route[idx + 1]
            yaw = math.atan2(ny - y, nx - x)
        elif poses:
            yaw = poses[-1].yaw
        else:
            yaw = 0.0
        poses.append(Pose(x=x, y=y, yaw=yaw))
    return poses


class TrajectorySkill(BaseSkill):
    """Return a named trajectory from local JSON files."""

    name = "trajectory"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.trajectory_dir = Path(config.get("trajectory_dir", DEFAULT_TRAJECTORY_DIR)).expanduser()
        self._records: Dict[tuple[str, str], tuple[TrajectoryRecord, bool]] = {}
        self._load_records()

    def reset(self) -> None:
        pass

    def act(self, request: SkillRequest) -> SkillResponse:
        start = self._request_name(request, _START_KEYS)
        end = self._request_name(request, _END_KEYS)
        return self.lookup(start, end)

    def lookup(self, start: str, end: str) -> SkillResponse:
        t0 = time.time()
        if not start or not end:
            return SkillResponse(
                service_error="name_error: missing start or end",
                latency_sec=time.time() - t0,
                metadata={"start": start, "end": end},
            )

        record_match = self._records.get((_normalize_name(start), _normalize_name(end)))
        if record_match is None:
            return SkillResponse(
                service_error=f"name_error: unknown trajectory start='{start}' end='{end}'",
                latency_sec=time.time() - t0,
                metadata={
                    "start": start,
                    "end": end,
                    "available_pairs": self.available_pairs(),
                },
            )

        record, reversed_route = record_match
        route = list(reversed(record.route)) if reversed_route else list(record.route)
        origin_world = record.destination_world if reversed_route else record.origin_world
        destination_world = record.origin_world if reversed_route else record.destination_world
        route_json = [[x, y] for x, y in route]
        raw_output = {
            "route": route_json,
            "origin_world": list(origin_world),
            "destination_world": list(destination_world),
            "start": start,
            "end": end,
            "trajectory_start": record.start,
            "trajectory_end": record.end,
            "trajectory_file": str(record.path),
            "reversed": reversed_route,
        }
        return SkillResponse(
            waypoint_plan=_pose_plan(route),
            stop=False,
            arrive_pred=0.0,
            reason=f"trajectory_found start='{start}' end='{end}' reversed={reversed_route}",
            latency_sec=time.time() - t0,
            raw_output=raw_output,
            metadata=dict(raw_output),
        )

    def available_pairs(self) -> List[Dict[str, str]]:
        pairs = []
        for record, reversed_route in self._records.values():
            start = record.end if reversed_route else record.start
            end = record.start if reversed_route else record.end
            pairs.append({"start": start, "end": end})
        return sorted(pairs, key=lambda item: (item["start"], item["end"]))

    def _request_name(self, request: SkillRequest, keys: Iterable[str]) -> str:
        return _first_string(request.metadata, keys)

    def _load_records(self) -> None:
        if not self.trajectory_dir.is_dir():
            return
        for path in sorted(self.trajectory_dir.glob("*.json")):
            record = self._load_record(path)
            key = (_normalize_name(record.start), _normalize_name(record.end))
            reverse_key = (_normalize_name(record.end), _normalize_name(record.start))
            self._records[key] = (record, False)
            self._records[reverse_key] = (record, True)

    def _load_record(self, path: Path) -> TrajectoryRecord:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a JSON object")

        start = _first_string(data, _START_KEYS)
        end = _first_string(data, _END_KEYS)
        if not start or not end:
            start, end = _names_from_filename(path)
        if not start or not end:
            raise ValueError(
                f"{path} must define start/end names or use a filename like start__end.json"
            )

        return TrajectoryRecord(
            start=start,
            end=end,
            route=_load_route(data.get("route"), path),
            origin_world=_load_world_point(data.get("origin_world"), path, "origin_world"),
            destination_world=_load_world_point(
                data.get("destination_world"),
                path,
                "destination_world",
            ),
            path=path,
        )
