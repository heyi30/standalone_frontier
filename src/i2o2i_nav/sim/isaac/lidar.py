"""Camera-bound PhysX 2D LiDAR helpers.

The implementation follows Isaac Sim's official PhysX LiDAR example:
``standalone_examples/api/isaacsim.sensors.physx/rotating_lidar_physX.py``.
Heavy Isaac Sim imports are intentionally deferred until ``create()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

DEFAULT_LIDAR_CONFIG = Path(__file__).resolve().parents[4] / "configs" / "sim" / "lidar.yaml"
DEFAULT_CONFIG_SECTION = "camera_bound_2d_lidar"


@dataclass(frozen=True)
class LidarConfig:
    """Configuration for a camera-bound PhysX 2D LiDAR."""

    enabled: bool = True
    prim_name: str = "CameraBound2DLidar"
    mount_height_m: float = 0.5
    min_range_m: float = 0.05
    max_range_m: float = 30.0
    accumulate: bool = False
    density: int = 720
    frequency_hz: float = 10.0
    horizontal_fov_deg: float = 360.0
    vertical_fov_deg: float = 0.0
    vertical_resolution_deg: float = 1.0
    draw: bool = False

    @property
    def horizontal_resolution_deg(self) -> float:
        return float(self.horizontal_fov_deg) / float(self.density)

    @property
    def local_translation(self) -> np.ndarray:
        return np.array([0.0, 0.0, -float(self.mount_height_m)], dtype=np.float64)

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
            vertical_fov_deg=float(data.get("vertical_fov_deg", 0.0)),
            vertical_resolution_deg=float(data.get("vertical_resolution_deg", 1.0)),
            draw=bool(data.get("draw", False)),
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
        if self.vertical_resolution_deg <= 0.0:
            raise ValueError("lidar vertical_resolution_deg must be > 0")


@dataclass
class LidarScan:
    """A single PhysX LiDAR frame."""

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
    raw_frame: Mapping[str, Any] = field(default_factory=dict)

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


class CameraBoundPhysXLidar:
    """Create and read a 2D PhysX LiDAR bound below a camera prim."""

    def __init__(self, config: LidarConfig | None = None):
        self.config = config or LidarConfig()
        self._enabled = bool(self.config.enabled)
        self._lidar = None
        self._prim_path: str | None = None
        self._accumulated_points: list[np.ndarray] = []

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path = DEFAULT_LIDAR_CONFIG,
        section: str = DEFAULT_CONFIG_SECTION,
    ) -> "CameraBoundPhysXLidar":
        return cls(load_lidar_config(config_path=config_path, section=section))

    @property
    def prim_path(self) -> str | None:
        return self._prim_path

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def create(self, camera_prim_path: str, world: Any | None = None):
        """Create the PhysX LiDAR as a child of ``camera_prim_path``.

        ``world`` is optional, but when provided the sensor is added through
        ``world.scene.add(...)`` just like NVIDIA's official standalone sample.
        """

        if self._lidar is not None:
            return self

        from isaacsim.sensors.physx import RotatingLidarPhysX

        camera_path = camera_prim_path.rstrip("/")
        prim_name = self.config.prim_name.strip("/")
        self._prim_path = f"{camera_path}/{prim_name}"

        sensor = RotatingLidarPhysX(
            prim_path=self._prim_path,
            name=prim_name,
            translation=self.config.local_translation,
            rotation_frequency=float(self.config.frequency_hz),
            fov=(float(self.config.horizontal_fov_deg), float(self.config.vertical_fov_deg)),
            resolution=(self.config.horizontal_resolution_deg, float(self.config.vertical_resolution_deg)),
            valid_range=(float(self.config.min_range_m), float(self.config.max_range_m)),
        )
        if world is not None and hasattr(world, "scene"):
            sensor = world.scene.add(sensor)

        self._lidar = sensor
        if hasattr(self._lidar, "initialize"):
            self._lidar.initialize()

        self._lidar.add_depth_data_to_frame()
        self._lidar.add_linear_depth_data_to_frame()
        self._lidar.add_azimuth_data_to_frame()
        self._lidar.add_point_cloud_data_to_frame()
        self._lidar.add_intensity_data_to_frame()

        if self.config.draw:
            self._lidar.enable_visualization()
        else:
            self._lidar.disable_visualization()

        if self._enabled:
            self._lidar.resume()
        else:
            self._lidar.pause()
        return self

    def enable(self) -> None:
        self._enabled = True
        if self._lidar is not None:
            self._lidar.resume()

    def disable(self) -> None:
        self._enabled = False
        if self._lidar is not None:
            self._lidar.pause()

    def enable_lidar(self) -> None:
        self.enable()

    def disable_lidar(self) -> None:
        self.disable()

    def get_lidar_data(self) -> LidarScan:
        if self._lidar is None or not self._enabled:
            return LidarScan(enabled=False)

        frame = self._lidar.get_current_frame() or {}
        point_cloud = _to_numpy(frame.get("point_cloud"))
        scan = LidarScan(
            enabled=True,
            time=float(frame.get("time") or 0.0),
            physics_step=int(frame.get("physics_step") or 0),
            depth=_to_numpy(frame.get("depth")),
            linear_depth=_to_numpy(frame.get("linear_depth")),
            azimuth=_to_numpy(frame.get("azimuth")),
            point_cloud=point_cloud,
            intensity=_to_numpy(frame.get("intensity")),
            num_rows=_safe_sensor_int(self._lidar, "get_num_rows"),
            num_cols=_safe_sensor_int(self._lidar, "get_num_cols"),
            raw_frame=frame,
        )
        if self.config.accumulate and point_cloud is not None and point_cloud.size:
            self._accumulated_points.append(np.array(point_cloud, copy=True))
        return scan

    def get_data(self) -> LidarScan:
        return self.get_lidar_data()

    def get_accumulated_points(self) -> np.ndarray:
        if not self._accumulated_points:
            return np.empty((0, 3), dtype=np.float32)
        return np.concatenate([points.reshape(-1, 3) for points in self._accumulated_points], axis=0)

    def clear_accumulated(self) -> None:
        self._accumulated_points.clear()


def _to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu") and hasattr(value.cpu(), "numpy"):
        value = value.cpu().numpy()
    return np.asarray(value)


def _safe_sensor_int(sensor: Any, method_name: str) -> int:
    method = getattr(sensor, method_name, None)
    if method is None:
        return 0
    try:
        return int(method())
    except Exception:
        return 0
