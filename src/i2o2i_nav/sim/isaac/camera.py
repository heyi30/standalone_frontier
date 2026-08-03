"""Isaac Sim D435i camera helpers used by I2O2I simulation.

The helpers here are migrated from the previously vendored D2D-NavAgent code
and live inside I2O2I so the repository can load and inspect USD scenes
without depending on another source tree.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np


D435I_WIDTH = 640
D435I_HEIGHT = 480
D435I_FX = 615.0
D435I_FY = 615.0
D435I_CX = 320.0
D435I_CY = 240.0
D435I_FOCAL_LENGTH = 1.88  # mm
D435I_H_APERTURE = D435I_FOCAL_LENGTH * D435I_WIDTH / D435I_FX
D435I_V_APERTURE = D435I_FOCAL_LENGTH * D435I_HEIGHT / D435I_FY
D435I_HFOV_DEG = 2.0 * math.degrees(math.atan(D435I_H_APERTURE / (2 * D435I_FOCAL_LENGTH)))


def _aperture_for_fov(hfov_deg: float) -> tuple[float, float]:
    """Compute horizontal/vertical aperture (mm) for a desired horizontal FOV."""
    h_aper = 2.0 * D435I_FOCAL_LENGTH * math.tan(math.radians(hfov_deg / 2.0))
    v_aper = h_aper * D435I_HEIGHT / D435I_WIDTH
    return h_aper, v_aper


def euler_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Convert roll/pitch/yaw in degrees to quaternion ``(w, x, y, z)``."""

    r = np.radians(roll_deg)
    p = np.radians(pitch_deg)
    y = np.radians(yaw_deg)
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y_ = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y_, z], dtype=np.float64)


class CameraPose:
    """Thread-safe mutable camera pose in world coordinates."""

    def __init__(self, pos, rot):
        self.x, self.y, self.z = pos
        self.roll, self.pitch, self.yaw = rot  # degrees
        self.speed = 0.5
        self.rot_speed = 5.0
        self._lock = threading.Lock()
        self._dirty = True
        self._snapshot_requested = False

    def set_pos(self, x, y, z) -> None:
        with self._lock:
            self.x, self.y, self.z = x, y, z
            self._dirty = True

    def set_rot(self, roll, pitch, yaw) -> None:
        with self._lock:
            self.roll, self.pitch, self.yaw = roll, pitch, yaw
            self._dirty = True

    def set_pose(self, x, y, z, roll, pitch, yaw) -> None:
        with self._lock:
            self.x, self.y, self.z = x, y, z
            self.roll, self.pitch, self.yaw = roll, pitch, yaw
            self._dirty = True

    def consume_if_dirty(self):
        """Return ``(position, orientation, dirty)`` and clear the dirty flag."""

        with self._lock:
            dirty = self._dirty
            self._dirty = False
            pos = np.array([self.x, self.y, self.z], dtype=np.float64)
            quat = euler_to_quat_wxyz(self.roll, self.pitch, self.yaw)
            return pos, quat, dirty

    def get_pos_rot(self):
        with self._lock:
            return [self.x, self.y, self.z], [self.roll, self.pitch, self.yaw]


@dataclass
class CameraAction:
    """Camera-space action with the same conventions as keyboard controls."""

    forward: float = 0.0
    strafe: float = 0.0
    vertical: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    done: bool = False
    enable_collision: bool = False
    collision_radius: float = 0.025
    collision_skin: float = 0.005


def _normalize_angle_deg(angle_deg: float) -> float:
    """Normalize an angle in degrees to the half-open range [-180, 180)."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def _camera_action_delta(yaw_deg: float, action: CameraAction) -> np.ndarray:
    yaw_rad = np.radians(yaw_deg)
    dx_fwd = np.cos(yaw_rad)
    dy_fwd = np.sin(yaw_rad)
    dx_right = np.cos(yaw_rad + np.pi / 2)
    dy_right = np.sin(yaw_rad + np.pi / 2)
    return np.array(
        [
            dx_fwd * action.forward + dx_right * action.strafe,
            dy_fwd * action.forward + dy_right * action.strafe,
            action.vertical,
        ],
        dtype=np.float64,
    )


def _sweep_sphere_delta(origin: np.ndarray, delta: np.ndarray, radius: float, skin: float) -> np.ndarray:
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-9:
        return delta

    from omni.physx import get_physx_scene_query_interface
    from pxr import Gf

    direction = delta / distance
    hit_info = get_physx_scene_query_interface().sweep_sphere_closest(
        float(radius),
        Gf.Vec3f(float(origin[0]), float(origin[1]), float(origin[2])),
        Gf.Vec3f(float(direction[0]), float(direction[1]), float(direction[2])),
        distance,
    )
    if hit_info["hit"]:
        return direction * max(0.0, float(hit_info["distance"]) - float(skin))
    return delta


def _resolve_sphere_sweep_delta(origin: np.ndarray, delta: np.ndarray, radius: float, skin: float) -> np.ndarray:
    direct_delta = _sweep_sphere_delta(origin, delta, radius, skin)
    if np.allclose(direct_delta, delta):
        return direct_delta

    horizontal_axes = [axis for axis in (0, 1) if abs(float(delta[axis])) > 1e-9]
    if len(horizontal_axes) < 2:
        return direct_delta

    candidates = [direct_delta]
    for axis_order in ((0, 1), (1, 0)):
        candidate = np.zeros(3, dtype=np.float64)
        current_origin = origin.copy()
        for axis in axis_order:
            axis_delta = np.zeros(3, dtype=np.float64)
            axis_delta[axis] = delta[axis]
            resolved_axis_delta = _sweep_sphere_delta(current_origin, axis_delta, radius, skin)
            candidate += resolved_axis_delta
            current_origin += resolved_axis_delta
        if abs(float(delta[2])) > 1e-9:
            z_delta = np.array([0.0, 0.0, delta[2]], dtype=np.float64)
            resolved_z_delta = _sweep_sphere_delta(current_origin, z_delta, radius, skin)
            candidate += resolved_z_delta
        candidates.append(candidate)

    return max(candidates, key=lambda candidate: float(np.dot(candidate, delta)))


def apply_camera_action(pose: CameraPose, action: CameraAction) -> None:
    """Apply a local camera motion to a mutable pose."""

    with pose._lock:
        origin = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
        yaw_deg = pose.yaw

    delta = _camera_action_delta(yaw_deg, action)
    if action.enable_collision:
        delta = _resolve_sphere_sweep_delta(origin, delta, action.collision_radius, action.collision_skin)

    with pose._lock:
        pose.x += float(delta[0])
        pose.y += float(delta[1])
        pose.z += float(delta[2])
        pose.pitch -= action.pitch
        pose.yaw = _normalize_angle_deg(pose.yaw + action.yaw)
        pose._dirty = True


def create_d435i_camera(
    camera_pos,
    camera_rot,
    headless: bool = False,
    prim_path: str = "/World/D435i_Camera",
    hfov_deg: float | None = None,
    bind_viewport: bool = True,
    enable_depth: bool = True,
):
    """Create a D435i-like RGB camera and optionally bind the viewport to it."""

    from isaacsim.sensors.camera import Camera
    from pxr import UsdGeom

    h_aper, v_aper = (D435I_H_APERTURE, D435I_V_APERTURE)
    if hfov_deg is not None:
        h_aper, v_aper = _aperture_for_fov(hfov_deg)

    quat = euler_to_quat_wxyz(*camera_rot)
    camera = Camera(
        prim_path=prim_path,
        position=np.array(camera_pos, dtype=np.float64),
        orientation=quat,
        frequency=20,
        resolution=(D435I_WIDTH, D435I_HEIGHT),
    )

    cam_api = UsdGeom.Camera(camera.prim)
    cam_api.GetFocalLengthAttr().Set(D435I_FOCAL_LENGTH)
    cam_api.GetHorizontalApertureAttr().Set(h_aper)
    cam_api.GetVerticalApertureAttr().Set(v_aper)
    cam_api.GetClippingRangeAttr().Set((0.1, 100.0))

    camera.initialize()

    if enable_depth:
        enable_camera_depth(camera)

    if not headless and bind_viewport:
        try:
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
            viewport.camera_path = prim_path
            print(f"[Info] Viewport active camera set to {prim_path}")
        except Exception as exc:
            print(f"[Warn] Could not set viewport camera: {exc}")

    print(f"[Info] D435i camera created at {prim_path} pos={camera_pos}, rot={camera_rot}")
    print(
        f"[Info] Intrinsics: fx={D435I_FX}, fy={D435I_FY}, "
        f"cx={D435I_CX}, cy={D435I_CY}, res={D435I_WIDTH}x{D435I_HEIGHT}"
    )
    return camera


def create_mounted_d435i_camera(
    prim_path: str,
    translation,
    orientation_wxyz,
    resolution=(D435I_WIDTH, D435I_HEIGHT),
    frequency: int = 20,
    camera_axes: str = "world",
    headless: bool = False,
    enable_depth: bool = True,
):
    """Create a D435i-like camera below an existing robot body prim."""

    from isaacsim.sensors.camera import Camera
    from pxr import UsdGeom

    camera = Camera(
        prim_path=prim_path,
        frequency=frequency,
        resolution=tuple(resolution),
    )
    camera.set_local_pose(
        translation=np.asarray(translation, dtype=np.float64),
        orientation=np.asarray(orientation_wxyz, dtype=np.float64),
        camera_axes=camera_axes,
    )

    cam_api = UsdGeom.Camera(camera.prim)
    cam_api.GetFocalLengthAttr().Set(D435I_FOCAL_LENGTH)
    cam_api.GetHorizontalApertureAttr().Set(D435I_H_APERTURE)
    cam_api.GetVerticalApertureAttr().Set(D435I_V_APERTURE)
    cam_api.GetClippingRangeAttr().Set((0.1, 100.0))

    if not headless:
        try:
            from omni.kit.viewport.utility import get_active_viewport

            get_active_viewport().camera_path = prim_path
        except Exception as exc:
            print(f"[Warn] Could not set viewport camera: {exc}")
    return camera


def enable_camera_depth(camera: Any) -> bool:
    """Attach a distance-to-image-plane annotator for metric depth capture.

    The annotator is stored on the camera object so :func:`read_camera_depth`
    can retrieve it later. Returns ``True`` on success.
    """
    if camera is None:
        return False
    if getattr(camera, "_depth_annotator", None) is not None:
        return True

    try:
        import omni.replicator.core as rep

        prim_path = str(getattr(camera, "prim_path", None) or camera.prim.GetPath())
        resolution = (D435I_WIDTH, D435I_HEIGHT)
        if hasattr(camera, "get_resolution"):
            resolution = tuple(camera.get_resolution())

        render_product = rep.create.render_product(prim_path, resolution=resolution)
        depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        depth_annotator.attach(render_product)

        camera._depth_annotator = depth_annotator
        camera._depth_render_product = render_product
        return True
    except Exception as exc:
        print(f"[Warn] Could not enable depth capture: {exc}")
        return False


def read_camera_depth(camera: Any) -> np.ndarray | None:
    """Read single-channel float32 metric depth from an Isaac Sim camera.

    Returns ``None`` if depth is not enabled, not yet available, or the camera
    does not expose a depth accessor.
    """
    if camera is None:
        return None

    annotator = getattr(camera, "_depth_annotator", None)
    if annotator is not None:
        try:
            data = annotator.get_data()
            if data is None:
                return None
            depth = np.asarray(data, dtype=np.float32).squeeze()
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if depth.ndim != 2:
                return None
            return depth
        except Exception as exc:
            print(f"[Warn] Could not read annotator depth: {exc}")
            return None

    get_depth = getattr(camera, "get_depth", None)
    if get_depth is None:
        return None
    try:
        depth = get_depth()
        if depth is None or depth.size == 0:
            return None
        depth = np.asarray(depth, dtype=np.float32).squeeze()
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            return None
        return depth
    except Exception as exc:
        print(f"[Warn] Could not read camera depth: {exc}")
        return None
