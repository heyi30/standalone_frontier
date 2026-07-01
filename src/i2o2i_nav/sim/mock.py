"""Mock simulator for I2O2I development and regression tests."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from i2o2i_nav.common.types import ControlCommand, ControlMode, Observation, Pose
from i2o2i_nav.sim.base import BaseSimulator, render_blank_front_image


class Region:
    """A 2D polygonal region with semantic tags."""

    def __init__(
        self,
        name: str,
        points: List[Tuple[float, float]],
        domain: str = "unknown",
        building: str = "unknown",
        floor: str = "unknown",
        place: str = "unknown",
        color: Tuple[int, int, int] = (128, 128, 128),
    ):
        self.name = name
        self.points = points
        self.domain = domain
        self.building = building
        self.floor = floor
        self.place = place
        self.color = color
        self._bbox = self._compute_bbox()

    def _compute_bbox(self) -> Tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))

    def contains(self, pose: Pose) -> bool:
        if not (self._bbox[0] <= pose.x <= self._bbox[2] and self._bbox[1] <= pose.y <= self._bbox[3]):
            return False
        # ray casting
        inside = False
        n = len(self.points)
        j = n - 1
        for i in range(n):
            xi, yi = self.points[i]
            xj, yj = self.points[j]
            if ((yi > pose.y) != (yj > pose.y)) and (
                pose.x < (xj - xi) * (pose.y - yi) / (yj - yi + 1e-12) + xi
            ):
                inside = not inside
            j = i
        return inside


class MockScene:
    """In-memory scene definition for mock simulator."""

    def __init__(self, config: Dict[str, Any]):
        self.name = config.get("name", "mock_scene")
        self.regions: List[Region] = []
        self.goals: Dict[str, Tuple[float, float]] = {}
        self.start_pose = Pose.from_dict(config.get("start_pose", {}))
        self.bounds = config.get("bounds", {"x_min": -5, "x_max": 25, "y_min": -5, "y_max": 25})
        self.resolution = config.get("resolution", 0.1)
        self._load_regions(config.get("regions", []))
        self._load_goals(config.get("goals", {}))

    def _load_regions(self, region_cfgs: List[Dict[str, Any]]) -> None:
        for cfg in region_cfgs:
            self.regions.append(
                Region(
                    name=cfg.get("name", "region"),
                    points=[(float(p[0]), float(p[1])) for p in cfg["points"]],
                    domain=cfg.get("domain", "unknown"),
                    building=cfg.get("building", "unknown"),
                    floor=cfg.get("floor", "unknown"),
                    place=cfg.get("place", "unknown"),
                    color=tuple(cfg.get("color", [128, 128, 128])),
                )
            )

    def _load_goals(self, goal_cfgs: Dict[str, Any]) -> None:
        for name, data in goal_cfgs.items():
            if isinstance(data, (list, tuple)) and len(data) >= 2:
                self.goals[name] = (float(data[0]), float(data[1]))
            elif isinstance(data, dict):
                self.goals[name] = (float(data["x"]), float(data["y"]))

    def query_region(self, pose: Pose) -> Optional[Region]:
        # later regions override earlier ones
        match: Optional[Region] = None
        for region in self.regions:
            if region.contains(pose):
                match = region
        return match

    def render_front(self, pose: Pose, height: int = 224, width: int = 224) -> np.ndarray:
        region = self.query_region(pose)
        color = region.color if region else (64, 64, 64)
        return render_blank_front_image(height, width, color)


class MockSimulator(BaseSimulator):
    """2D mock simulator with polygonal regions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scene: Optional[MockScene] = None
        self._pose = Pose()
        self._step = 0
        self._collision_count = 0
        self._off_navmesh_count = 0
        self._history: List[Pose] = []
        self._closed = False

    # ── BaseSimulator API ────────────────────────────────────────────────

    def reset(self, episode_config: Dict[str, Any]) -> Observation:
        scene_name = episode_config.get("scene_id", "mock_l3_default")
        scene_config = self._resolve_scene_config(scene_name)
        self.scene = MockScene(scene_config)
        self._pose = Pose.from_dict(episode_config.get("start_pose", self.scene.start_pose.to_dict()))
        self._step = 0
        self._collision_count = 0
        self._off_navmesh_count = 0
        self._history = [self._pose]
        return self.get_observation()

    def step(self, command: ControlCommand) -> Observation:
        if self.scene is None:
            raise RuntimeError("Simulator not reset")

        new_pose = self._apply_command(command)
        collided = self.check_collision(new_pose)
        if collided:
            self._collision_count += 1
            # stay in place on collision
            new_pose = self._pose

        off_navmesh = not self.is_navigable(new_pose)
        if off_navmesh:
            self._off_navmesh_count += 1

        self._pose = new_pose
        self._step += 1
        self._history.append(self._pose)
        return self.get_observation()

    def get_observation(self) -> Observation:
        if self.scene is None:
            raise RuntimeError("Simulator not reset")
        return Observation(
            rgb_front=self.scene.render_front(self._pose),
            pose=Pose(self._pose.x, self._pose.y, self._pose.yaw),
            step=self._step,
            timestamp=time.time(),
            metadata={
                "collision_count": self._collision_count,
                "off_navmesh_count": self._off_navmesh_count,
                "region": self.region_name,
            },
        )

    def get_pose(self) -> Pose:
        return Pose(self._pose.x, self._pose.y, self._pose.yaw)

    def check_collision(self, pose: Optional[Pose] = None) -> bool:
        p = pose or self._pose
        if self.scene is None:
            return False
        bounds = self.scene.bounds
        if (
            p.x < bounds.get("x_min", -1e9)
            or p.x > bounds.get("x_max", 1e9)
            or p.y < bounds.get("y_min", -1e9)
            or p.y > bounds.get("y_max", 1e9)
        ):
            return True
        # Optional: collision polygons can be added later; for now only bounds.
        return False

    def is_navigable(self, pose: Optional[Pose] = None) -> bool:
        p = pose or self._pose
        if self.scene is None:
            return False
        region = self.scene.query_region(p)
        if region is None:
            return False
        return region.domain in ("indoor", "outdoor", "semi_outdoor", "transition")

    def query_region(self, pose: Optional[Pose] = None) -> Dict[str, Any]:
        p = pose or self._pose
        if self.scene is None:
            return {"name": "unknown"}
        region = self.scene.query_region(p)
        if region is None:
            return {"name": "unknown", "domain": "unknown", "building": "unknown", "floor": "unknown", "place": "unknown"}
        return {
            "name": region.name,
            "domain": region.domain,
            "building": region.building,
            "floor": region.floor,
            "place": region.place,
        }

    def distance_to_goal(self, goal_name: str) -> float:
        if self.scene is None:
            return float("inf")
        target = self.scene.goals.get(goal_name)
        if target is None:
            return float("inf")
        return math.hypot(self._pose.x - target[0], self._pose.y - target[1])

    def close(self) -> None:
        self._closed = True

    @property
    def action_space(self) -> List[str]:
        return ["forward", "left", "right", "stop"]

    # ── Helpers ──────────────────────────────────────────────────────────

    def _resolve_scene_config(self, scene_id: str) -> Dict[str, Any]:
        scenes = self.config.get("scenes", {})
        if scene_id in scenes:
            return scenes[scene_id]
        # fallback default scene
        return _default_l3_scene()

    def _apply_command(self, command: ControlCommand) -> Pose:
        if command.stop or command.mode == ControlMode.STOP:
            return Pose(self._pose.x, self._pose.y, self._pose.yaw)

        if command.mode == ControlMode.VELOCITY:
            dt = self.config.get("dt", 0.5)
            v = command.v
            w = command.w
            yaw = self._pose.yaw + w * dt
            x = self._pose.x + v * math.cos(yaw) * dt
            y = self._pose.y + v * math.sin(yaw) * dt
            return Pose(x, y, yaw)

        if command.mode == ControlMode.WAYPOINT and command.target_pose is not None:
            t = command.target_pose
            dx = t.x - self._pose.x
            dy = t.y - self._pose.y
            dist = math.hypot(dx, dy)
            max_step = self.config.get("max_step_distance", 0.5)
            if dist <= max_step:
                return Pose(t.x, t.y, t.yaw)
            ratio = max_step / dist
            nx = self._pose.x + dx * ratio
            ny = self._pose.y + dy * ratio
            yaw = math.atan2(dy, dx)
            return Pose(nx, ny, yaw)

        return Pose(self._pose.x, self._pose.y, self._pose.yaw)

    @property
    def region_name(self) -> str:
        region = self.scene.query_region(self._pose) if self.scene else None
        return region.name if region else "unknown"


def _default_l3_scene() -> Dict[str, Any]:
    """Default L3 scene: source building -> outdoor -> target building."""
    return {
        "name": "mock_l3_default",
        "start_pose": {"x": 2.0, "y": 2.0, "yaw": 0.0},
        "bounds": {"x_min": -1, "x_max": 21, "y_min": -1, "y_max": 11},
        "regions": [
            {
                "name": "source_indoor",
                "points": [[0, 0], [5, 0], [5, 5], [0, 5]],
                "domain": "indoor",
                "building": "source_building",
                "floor": "1F",
                "place": "corridor",
                "color": [200, 200, 220],
            },
            {
                "name": "source_exit_zone",
                "points": [[5, 1.5], [6, 1.5], [6, 3.5], [5, 3.5]],
                "domain": "transition",
                "building": "source_building",
                "floor": "1F",
                "place": "portal",
                "color": [180, 180, 100],
            },
            {
                "name": "outdoor_path",
                "points": [[6, 0], [20, 0], [20, 10], [6, 10]],
                "domain": "outdoor",
                "building": "unknown",
                "floor": "outdoor",
                "place": "sidewalk",
                "color": [100, 160, 100],
            },
            {
                "name": "target_entrance_zone",
                "points": [[14, 1.5], [15, 1.5], [15, 3.5], [14, 3.5]],
                "domain": "transition",
                "building": "target_building",
                "floor": "1F",
                "place": "portal",
                "color": [180, 180, 100],
            },
            {
                "name": "target_indoor",
                "points": [[15, 0], [20, 0], [20, 5], [15, 5]],
                "domain": "indoor",
                "building": "target_building",
                "floor": "1F",
                "place": "lobby",
                "color": [200, 200, 220],
            },
        ],
        "goals": {
            "source_exit": (5.5, 2.5),
            "target_entrance": (14.5, 2.5),
            "target_poi": (18.0, 2.5),
        },
    }
