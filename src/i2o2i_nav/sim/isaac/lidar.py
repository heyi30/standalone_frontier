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
DEFAULT_VISUALIZATION_SECTION = "opencv_visualization"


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
    raycast_fallback: bool = True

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
            raycast_fallback=bool(data.get("raycast_fallback", True)),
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
    num_cols_in_last_step: int = 0
    source: str = "physx_lidar"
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
            "num_cols_in_last_step": self.num_cols_in_last_step,
            "source": self.source,
            "depth_count": _array_count(self.depth),
            "linear_depth_count": _array_count(self.linear_depth),
            "azimuth_count": _array_count(self.azimuth),
            "point_count": _point_count(self.point_cloud),
            "intensity_count": _array_count(self.intensity),
            "raw_keys": tuple(str(key) for key in self.raw_frame.keys()),
            "range_count": int(valid.size),
            "range_min_m": float(valid.min()) if valid.size else None,
            "range_max_m": float(valid.max()) if valid.size else None,
            "range_mean_m": float(valid.mean()) if valid.size else None,
        }


@dataclass(frozen=True)
class LidarVisualizationConfig:
    """OpenCV visualization settings for a 2D LiDAR scan."""

    enabled: bool = True
    python_executable: str = "python3"
    window_name: str = "CameraBound2DLidar"
    image_size_px: int = 640
    range_m: float = 30.0
    draw_rays: bool = True
    point_radius_px: int = 2
    wait_key_ms: int = 1

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "LidarVisualizationConfig":
        data = dict(data or {})
        cfg = cls(
            enabled=bool(data.get("enabled", True)),
            python_executable=str(data.get("python_executable", "python3")),
            window_name=str(data.get("window_name", "CameraBound2DLidar")),
            image_size_px=int(data.get("image_size_px", 640)),
            range_m=float(data.get("range_m", 30.0)),
            draw_rays=bool(data.get("draw_rays", True)),
            point_radius_px=int(data.get("point_radius_px", 2)),
            wait_key_ms=int(data.get("wait_key_ms", 1)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.python_executable.strip():
            raise ValueError("lidar visualization python_executable must not be empty")
        if not self.window_name.strip():
            raise ValueError("lidar visualization window_name must not be empty")
        if self.image_size_px <= 0:
            raise ValueError("lidar visualization image_size_px must be > 0")
        if self.range_m <= 0.0:
            raise ValueError("lidar visualization range_m must be > 0")
        if self.point_radius_px <= 0:
            raise ValueError("lidar visualization point_radius_px must be > 0")
        if self.wait_key_ms < 1:
            raise ValueError("lidar visualization wait_key_ms must be >= 1")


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


def load_lidar_visualization_config(
    config_path: str | Path = DEFAULT_LIDAR_CONFIG,
    section: str = DEFAULT_VISUALIZATION_SECTION,
) -> LidarVisualizationConfig:
    """Load OpenCV LiDAR visualization config from YAML."""

    path = Path(config_path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if section and isinstance(data, Mapping) and section in data:
        data = data[section]
    return LidarVisualizationConfig.from_mapping(data if isinstance(data, Mapping) else {})


def render_lidar_scan_opencv(
    scan: LidarScan,
    config: LidarVisualizationConfig | None = None,
    max_range_m: float | None = None,
) -> np.ndarray:
    """Render a top-down 2D LiDAR scan image with OpenCV drawing APIs.

    The image frame follows the project convention: +x/front is up on screen,
    +y/left is left on screen, and the sensor is at image center.
    """

    import cv2

    cfg = config or LidarVisualizationConfig()
    size = int(cfg.image_size_px)
    center = size // 2
    range_m = float(max_range_m or cfg.range_m)
    scale = (size * 0.45) / max(range_m, 1e-6)

    image = np.full((size, size, 3), (18, 20, 22), dtype=np.uint8)
    _draw_lidar_grid(image, range_m=range_m, scale=scale, center=center)

    points_xy = _scan_xy_points(scan)
    valid_points = _filter_scan_points(points_xy, max_range_m=range_m)
    if valid_points.size:
        pixels = _points_to_lidar_pixels(valid_points, scale=scale, center=center)
        if cfg.draw_rays:
            for pixel in pixels:
                cv2.line(image, (center, center), tuple(pixel), (56, 60, 66), 1, cv2.LINE_AA)
        for pixel in pixels:
            cv2.circle(image, tuple(pixel), int(cfg.point_radius_px), (0, 220, 255), -1, cv2.LINE_AA)

    cv2.circle(image, (center, center), 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(image, (center, center), (center, max(8, center - 64)), (70, 230, 90), 2, cv2.LINE_AA)
    cv2.arrowedLine(image, (center, center), (max(8, center - 64), center), (80, 180, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "+x front", (center + 8, max(18, center - 68)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 230, 90), 1)
    cv2.putText(image, "+y left", (max(8, center - 118), center - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 180, 255), 1)

    summary = scan.summary()
    text = (
        f"enabled={summary['enabled']} pts={valid_points.shape[0]} "
        f"min={_fmt_m(summary['range_min_m'])} mean={_fmt_m(summary['range_mean_m'])} "
        f"max={_fmt_m(summary['range_max_m'])}"
    )
    cv2.putText(image, text, (12, size - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    return image


class CameraBoundPhysXLidar:
    """Create and read a 2D PhysX LiDAR bound below a camera prim."""

    def __init__(self, config: LidarConfig | None = None):
        self.config = config or LidarConfig()
        self._enabled = bool(self.config.enabled)
        self._lidar = None
        self._prim_path: str | None = None
        self._accumulated_points: list[np.ndarray] = []
        self._world_position = np.array([0.0, 0.0, -float(self.config.mount_height_m)], dtype=np.float64)
        self._camera_yaw_deg = 0.0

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

    def create(
        self,
        camera_prim_path: str,
        world: Any | None = None,
        camera_position: Any | None = None,
        camera_yaw_deg: float = 0.0,
    ):
        """Create the PhysX LiDAR bound to ``camera_prim_path``.

        ``world`` is optional, but when provided the sensor is added through
        ``world.scene.add(...)`` just like NVIDIA's official standalone sample.
        The LiDAR is a sibling prim instead of a USD Camera child so its axes
        remain in the project body frame: +x front, +y left, +z up.
        """

        if self._lidar is not None:
            return self

        from isaacsim.sensors.physx import RotatingLidarPhysX

        camera_path = camera_prim_path.rstrip("/")
        prim_name = self.config.prim_name.strip("/")
        self._prim_path = f"{camera_path}_{prim_name}"
        position = _lidar_world_position(camera_position, self.config.mount_height_m)
        orientation = _lidar_world_orientation(camera_yaw_deg)
        self._world_position = np.array(position, copy=True)
        self._camera_yaw_deg = float(camera_yaw_deg)

        sensor = RotatingLidarPhysX(
            prim_path=self._prim_path,
            name=prim_name,
            position=position,
            orientation=orientation,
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

    def set_camera_world_pose(self, camera_position: Any, camera_yaw_deg: float) -> None:
        self._world_position = _lidar_world_position(camera_position, self.config.mount_height_m)
        self._camera_yaw_deg = float(camera_yaw_deg)
        if self._lidar is None:
            return
        self._lidar.set_world_pose(
            position=self._world_position,
            orientation=_lidar_world_orientation(camera_yaw_deg),
        )

    def set_camera_pose(self, camera_pose: Any) -> None:
        position, rotation = camera_pose.get_pos_rot()
        self.set_camera_world_pose(position, float(rotation[2]))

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
            num_cols_in_last_step=_safe_sensor_int(self._lidar, "get_num_cols_in_last_step"),
            source="physx_lidar",
            raw_frame=frame,
        )
        if self.config.raycast_fallback and scan.summary()["range_count"] == 0:
            scan = self._get_raycast_fallback_data(scan)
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

    def _get_raycast_fallback_data(self, native_scan: LidarScan) -> LidarScan:
        import omni.physx

        scene_query = omni.physx.get_physx_scene_query_interface()
        ranges, azimuth, point_cloud, intensity = _raycast_lidar_frame(
            scene_query=scene_query,
            origin=self._world_position,
            yaw_deg=self._camera_yaw_deg,
            density=int(self.config.density),
            horizontal_fov_deg=float(self.config.horizontal_fov_deg),
            min_range_m=float(self.config.min_range_m),
            max_range_m=float(self.config.max_range_m),
        )
        return LidarScan(
            enabled=True,
            time=native_scan.time,
            physics_step=native_scan.physics_step,
            depth=ranges,
            linear_depth=ranges,
            azimuth=azimuth,
            point_cloud=point_cloud,
            intensity=intensity,
            num_rows=1,
            num_cols=int(self.config.density),
            num_cols_in_last_step=int(self.config.density),
            source="physx_scene_query",
            raw_frame={
                "time": native_scan.time,
                "physics_step": native_scan.physics_step,
                "source": "physx_scene_query",
            },
        )


def _scan_xy_points(scan: LidarScan) -> np.ndarray:
    if scan.point_cloud is not None:
        points = np.asarray(scan.point_cloud, dtype=np.float32)
        if points.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        if points.ndim == 1:
            if points.size < 3:
                return np.empty((0, 2), dtype=np.float32)
            points = points[: points.size - (points.size % 3)].reshape(-1, 3)
        else:
            points = points.reshape(-1, points.shape[-1])
        if points.shape[1] < 2:
            return np.empty((0, 2), dtype=np.float32)
        return points[:, :2]

    ranges = scan.ranges
    azimuth = scan.azimuth
    if ranges is None or azimuth is None:
        return np.empty((0, 2), dtype=np.float32)

    range_values = np.asarray(ranges, dtype=np.float32).reshape(-1)
    azimuth_values = np.asarray(azimuth, dtype=np.float32).reshape(-1)
    count = min(range_values.size, azimuth_values.size)
    if count == 0:
        return np.empty((0, 2), dtype=np.float32)

    range_values = range_values[:count]
    azimuth_values = azimuth_values[:count]
    x = range_values * np.cos(azimuth_values)
    y = range_values * np.sin(azimuth_values)
    return np.stack((x, y), axis=1)


def _filter_scan_points(points_xy: np.ndarray, max_range_m: float) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    points = points.reshape(-1, 2)
    distances = np.linalg.norm(points, axis=1)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(distances) & (distances > 0.0) & (distances <= max_range_m)
    return points[valid]


def _lidar_world_position(camera_position: Any | None, mount_height_m: float) -> np.ndarray:
    if camera_position is None:
        position = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    else:
        position = np.asarray(camera_position, dtype=np.float64).reshape(-1)[:3]
    return np.array(
        [float(position[0]), float(position[1]), float(position[2]) - float(mount_height_m)],
        dtype=np.float64,
    )


def _lidar_world_orientation(camera_yaw_deg: float) -> np.ndarray:
    from i2o2i_nav.sim.isaac.camera import euler_to_quat_wxyz

    return euler_to_quat_wxyz(0.0, 0.0, float(camera_yaw_deg))


def _raycast_lidar_frame(
    scene_query: Any,
    origin: np.ndarray,
    yaw_deg: float,
    density: int,
    horizontal_fov_deg: float,
    min_range_m: float,
    max_range_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = max(1, int(density))
    fov_rad = np.deg2rad(float(horizontal_fov_deg))
    yaw_rad = np.deg2rad(float(yaw_deg))
    azimuth = np.linspace(0.0, fov_rad, count, endpoint=False, dtype=np.float32)
    ranges = np.zeros((count, 1), dtype=np.float32)
    intensity = np.zeros((count, 1), dtype=np.float32)
    points = np.zeros((count, 1, 3), dtype=np.float32)
    origin_tuple = tuple(float(v) for v in np.asarray(origin, dtype=np.float64).reshape(-1)[:3])

    for idx, angle in enumerate(azimuth):
        world_angle = yaw_rad + float(angle)
        direction = (float(np.cos(world_angle)), float(np.sin(world_angle)), 0.0)
        hit = scene_query.raycast_closest(origin_tuple, direction, float(max_range_m))
        distance = float(max_range_m)
        hit_valid = bool(hit.get("hit"))
        if hit_valid:
            distance = float(hit.get("distance", max_range_m))
        if distance < float(min_range_m) or distance > float(max_range_m):
            distance = 0.0
            hit_valid = False
        ranges[idx, 0] = distance
        intensity[idx, 0] = 1.0 if hit_valid else 0.0
        points[idx, 0, 0] = distance * float(np.cos(angle))
        points[idx, 0, 1] = distance * float(np.sin(angle))

    return ranges, azimuth, points, intensity


def _points_to_lidar_pixels(points_xy: np.ndarray, scale: float, center: int) -> np.ndarray:
    pixels = np.empty((points_xy.shape[0], 2), dtype=np.int32)
    pixels[:, 0] = np.rint(float(center) - points_xy[:, 1] * float(scale)).astype(np.int32)
    pixels[:, 1] = np.rint(float(center) - points_xy[:, 0] * float(scale)).astype(np.int32)
    return pixels


def _draw_lidar_grid(image: np.ndarray, range_m: float, scale: float, center: int) -> None:
    import cv2

    size = image.shape[0]
    for frac in (0.25, 0.5, 0.75, 1.0):
        radius_px = int(round(range_m * frac * scale))
        cv2.circle(image, (center, center), radius_px, (58, 64, 70), 1, cv2.LINE_AA)
        label = f"{range_m * frac:.1f}m"
        cv2.putText(
            image,
            label,
            (center + radius_px + 4, center - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (110, 118, 126),
            1,
        )
    cv2.line(image, (center, 0), (center, size - 1), (42, 46, 52), 1, cv2.LINE_AA)
    cv2.line(image, (0, center), (size - 1, center), (42, 46, 52), 1, cv2.LINE_AA)


def _fmt_m(value: Any) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.2f}m"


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
