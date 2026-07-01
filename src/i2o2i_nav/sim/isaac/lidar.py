"""Camera-bound raycast 2D LiDAR helpers.

The LiDAR uses Isaac Sim's PhysX scene-query interface to cast a planar scan
from a pose below the camera.  Heavy Isaac Sim imports are intentionally
deferred until ``create()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

DEFAULT_LIDAR_CONFIG = Path(__file__).resolve().parents[4] / "configs" / "sim" / "lidar.yaml"
DEFAULT_CONFIG_SECTION = "camera_bound_2d_lidar"


@dataclass(frozen=True)
class LidarConfig:
    """Configuration for a camera-bound raycast 2D LiDAR."""

    enabled: bool = True
    prim_name: str = "CameraBound2DLidar"
    mount_height_m: float = 0.5
    min_range_m: float = 0.05
    max_range_m: float = 30.0
    accumulate: bool = False
    density: int = 720
    frequency_hz: float = 10.0
    horizontal_fov_deg: float = 360.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "LidarConfig":
        data = dict(data or {})
        cfg = cls(
            enabled=bool(data.get("enabled", True)),
            prim_name=str(data.get("prim_name", "CameraBound2DLidar")),
            mount_height_m=float(data.get("mount_height_m", 0.5)),
            min_range_m=float(data.get("min_range_m", 0.05)),
            max_range_m=float(data.get("max_range_m", 30.0)),
            accumulate=bool(data.get("accumulate", False)),
            density=int(data.get("density", 720)),
            frequency_hz=float(data.get("frequency_hz", 10.0)),
            horizontal_fov_deg=float(data.get("horizontal_fov_deg", 360.0)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.prim_name.strip():
            raise ValueError("lidar prim_name must not be empty")
        if self.mount_height_m < 0.0:
            raise ValueError("lidar mount_height_m must be >= 0")
        if self.min_range_m <= 0.0:
            raise ValueError("lidar min_range_m must be > 0")
        if self.max_range_m <= self.min_range_m:
            raise ValueError("lidar max_range_m must be greater than min_range_m")
        if self.density <= 0:
            raise ValueError("lidar density must be > 0")
        if self.frequency_hz <= 0.0:
            raise ValueError("lidar frequency_hz must be > 0")
        if self.horizontal_fov_deg <= 0.0:
            raise ValueError("lidar horizontal_fov_deg must be > 0")


@dataclass
class LidarScan:
    """A single raycast LiDAR frame."""

    enabled: bool
    time: float = 0.0
    physics_step: int = 0
    depth: np.ndarray | None = None
    linear_depth: np.ndarray | None = None
    azimuth: np.ndarray | None = None
    point_cloud: np.ndarray | None = None
    intensity: np.ndarray | None = None
    num_rows: int = 0
    num_cols: int = 0
    num_cols_in_last_step: int = 0
    source: str = "raycast"

    @property
    def ranges(self) -> np.ndarray | None:
        return self.linear_depth if self.linear_depth is not None else self.depth

    def summary(self) -> dict[str, Any]:
        ranges = self.ranges
        valid = np.asarray([], dtype=np.float32)
        if ranges is not None:
            arr = np.asarray(ranges, dtype=np.float32).reshape(-1)
            valid = arr[np.isfinite(arr) & (arr > 0.0)]

        return {
            "enabled": self.enabled,
            "time": self.time,
            "physics_step": self.physics_step,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "num_cols_in_last_step": self.num_cols_in_last_step,
            "source": self.source,
            "depth_count": _array_count(self.depth),
            "linear_depth_count": _array_count(self.linear_depth),
            "azimuth_count": _array_count(self.azimuth),
            "point_count": _point_count(self.point_cloud),
            "intensity_count": _array_count(self.intensity),
            "range_count": int(valid.size),
            "range_min_m": float(valid.min()) if valid.size else None,
            "range_max_m": float(valid.max()) if valid.size else None,
            "range_mean_m": float(valid.mean()) if valid.size else None,
        }


def load_lidar_config(
    config_path: str | Path = DEFAULT_LIDAR_CONFIG,
    section: str = DEFAULT_CONFIG_SECTION,
) -> LidarConfig:
    """Load the LiDAR config from YAML."""

    path = Path(config_path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if section and isinstance(data, Mapping) and section in data:
        data = data[section]
    return LidarConfig.from_mapping(data if isinstance(data, Mapping) else {})


class CameraBoundRaycastLidar:
    """Create and read a camera-bound 2D LiDAR using PhysX scene-query rays."""

    def __init__(self, config: LidarConfig | None = None):
        self.config = config or LidarConfig()
        self._enabled = bool(self.config.enabled)
        self._created = False
        self._world = None
        self._scene_query = None
        self._prim_path: str | None = None
        self._accumulated_points: list[np.ndarray] = []
        self._world_position = np.array([0.0, 0.0, -float(self.config.mount_height_m)], dtype=np.float64)
        self._camera_yaw_deg = 0.0
        self._scan_step = 0

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path = DEFAULT_LIDAR_CONFIG,
        section: str = DEFAULT_CONFIG_SECTION,
    ) -> "CameraBoundRaycastLidar":
        return cls(load_lidar_config(config_path=config_path, section=section))

    @property
    def prim_path(self) -> str | None:
        return self._prim_path

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def create(
        self,
        camera_prim_path: str,
        world: Any | None = None,
        camera_position: Any | None = None,
        camera_yaw_deg: float = 0.0,
    ):
        """Create the raycast LiDAR bound to ``camera_prim_path``.

        The raycast LiDAR does not create a USD sensor prim.  ``prim_path`` is
        kept as a stable identifier while rays are cast from the tracked
        world pose below the camera.  The scan frame follows the project body
        convention: +x front, +y left, +z up.
        """

        if self._created:
            return self

        import omni.physx

        camera_path = camera_prim_path.rstrip("/")
        prim_name = self.config.prim_name.strip("/")
        self._prim_path = f"{camera_path}_{prim_name}"
        position = _lidar_world_position(camera_position, self.config.mount_height_m)
        self._world_position = np.array(position, copy=True)
        self._camera_yaw_deg = float(camera_yaw_deg)
        self._world = world
        self._scene_query = omni.physx.get_physx_scene_query_interface()
        self._created = True
        return self

    def set_camera_world_pose(self, camera_position: Any, camera_yaw_deg: float) -> None:
        self._world_position = _lidar_world_position(camera_position, self.config.mount_height_m)
        self._camera_yaw_deg = float(camera_yaw_deg)

    def set_camera_pose(self, camera_pose: Any) -> None:
        position, rotation = camera_pose.get_pos_rot()
        self.set_camera_world_pose(position, float(rotation[2]))

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def enable_lidar(self) -> None:
        self.enable()

    def disable_lidar(self) -> None:
        self.disable()

    def get_lidar_data(self) -> LidarScan:
        if not self._created or not self._enabled:
            return LidarScan(enabled=False)

        self._scan_step += 1
        ranges, azimuth, point_cloud, intensity = _raycast_lidar_frame(
            scene_query=self._scene_query,
            origin=self._world_position,
            yaw_deg=self._camera_yaw_deg,
            density=int(self.config.density),
            horizontal_fov_deg=float(self.config.horizontal_fov_deg),
            min_range_m=float(self.config.min_range_m),
            max_range_m=float(self.config.max_range_m),
        )
        time_s = _safe_world_float(self._world, ("current_time", "get_current_time"))
        if time_s is None:
            time_s = float(self._scan_step) / float(self.config.frequency_hz)
        physics_step = _safe_world_int(
            self._world,
            ("current_time_step_index", "get_current_time_step_index"),
        )
        if physics_step is None:
            physics_step = self._scan_step

        scan = LidarScan(
            enabled=True,
            time=float(time_s),
            physics_step=int(physics_step),
            depth=ranges,
            linear_depth=ranges,
            azimuth=azimuth,
            point_cloud=point_cloud,
            intensity=intensity,
            num_rows=1,
            num_cols=int(self.config.density),
            num_cols_in_last_step=int(self.config.density),
            source="raycast",
        )
        if self.config.accumulate and scan.point_cloud is not None and scan.point_cloud.size:
            self._accumulated_points.append(np.array(scan.point_cloud, copy=True))
        return scan

    def get_data(self) -> LidarScan:
        return self.get_lidar_data()

    def get_accumulated_points(self) -> np.ndarray:
        if not self._accumulated_points:
            return np.empty((0, 3), dtype=np.float32)
        return np.concatenate([points.reshape(-1, 3) for points in self._accumulated_points], axis=0)

    def clear_accumulated(self) -> None:
        self._accumulated_points.clear()

def _lidar_world_position(camera_position: Any | None, mount_height_m: float) -> np.ndarray:
    if camera_position is None:
        position = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    else:
        position = np.asarray(camera_position, dtype=np.float64).reshape(-1)[:3]
    return np.array(
        [float(position[0]), float(position[1]), float(position[2]) - float(mount_height_m)],
        dtype=np.float64,
    )


def _raycast_lidar_frame(
    scene_query: Any,
    origin: np.ndarray,
    yaw_deg: float,
    density: int,
    horizontal_fov_deg: float,
    min_range_m: float,
    max_range_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if scene_query is None:
        import omni.physx

        scene_query = omni.physx.get_physx_scene_query_interface()

    count = max(1, int(density))
    fov_rad = np.deg2rad(float(horizontal_fov_deg))
    yaw_rad = np.deg2rad(float(yaw_deg))
    azimuth = np.linspace(0.0, fov_rad, count, endpoint=False, dtype=np.float32)
    ranges = np.zeros((count, 1), dtype=np.float32)
    intensity = np.zeros((count, 1), dtype=np.float32)
    points = np.zeros((count, 1, 3), dtype=np.float32)
    origin_tuple = tuple(float(v) for v in np.asarray(origin, dtype=np.float64).reshape(-1)[:3])
    min_range = float(min_range_m)
    max_range = float(max_range_m)

    for idx, angle in enumerate(azimuth):
        world_angle = yaw_rad + float(angle)
        direction = (float(np.cos(world_angle)), float(np.sin(world_angle)), 0.0)
        hit = scene_query.raycast_closest(origin_tuple, direction, max_range)
        if not hit.get("hit"):
            continue

        distance = float(hit.get("distance", 0.0))
        if distance < min_range or distance > max_range:
            continue

        ranges[idx, 0] = distance
        intensity[idx, 0] = 1.0
        points[idx, 0, 0] = distance * float(np.cos(angle))
        points[idx, 0, 1] = distance * float(np.sin(angle))

    return ranges, azimuth, points, intensity


def _safe_world_float(world: Any, names: tuple[str, ...]) -> float | None:
    for name in names:
        value = _safe_world_attr(world, name)
        if value is not None:
            return float(value)
    return None


def _safe_world_int(world: Any, names: tuple[str, ...]) -> int | None:
    for name in names:
        value = _safe_world_attr(world, name)
        if value is not None:
            return int(value)
    return None


def _safe_world_attr(world: Any, name: str) -> Any | None:
    if world is None:
        return None
    attr = getattr(world, name, None)
    if attr is None:
        return None
    try:
        return attr() if callable(attr) else attr
    except Exception:
        return None


def _array_count(value: np.ndarray | None) -> int:
    if value is None:
        return 0
    return int(np.asarray(value).size)


def _point_count(value: np.ndarray | None) -> int:
    if value is None:
        return 0
    points = np.asarray(value)
    if points.size == 0:
        return 0
    if points.ndim == 1:
        return int(points.size // 3)
    return int(points.reshape(-1, points.shape[-1]).shape[0])
