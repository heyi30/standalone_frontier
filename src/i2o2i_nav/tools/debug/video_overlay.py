#!/usr/bin/env python3
"""Offline trajectory overlay renderer for saved episode videos.

Produces two visualizations:

1. **First-person overlay** ``episode_overlay.mp4``: the front-view RGB frame
   with the global route and current VLN waypoints projected onto the image
   plane, plus a 400x400 side panel showing the occupancy grid map with the
   same trajectories drawn in map coordinates.

2. **Grid-map panel only** ``episode_grid_map.mp4`` (optional): just the
   side-panel content.

The renderer is fully offline and only depends on Pillow and imageio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


try:
    import imageio
except ImportError:  # pragma: no cover
    imageio = None


Point2D = Tuple[float, float]
Point3D = Tuple[float, float, float]


def _load_frame(path: Path) -> Optional[np.ndarray]:
    try:
        img = Image.open(path).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    except Exception:
        return None


@dataclass
class CameraParams:
    """Camera intrinsics and image size for first-person projection.

    ``height_m`` is treated as the absolute camera optical-center height when
    positive. When zero or negative the pose z (``obs.metadata["z"]``) is used.
    """

    width: int = 640
    height: int = 480
    hfov_deg: float = 90.0
    pitch_deg: float = 0.0
    height_m: float = 0.0

    @property
    def fx(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.hfov_deg) / 2.0))

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0


@dataclass
class GridMapParams:
    """Grid-map coordinate conversion parameters."""

    width: int = 400
    height: int = 400
    meters_per_pixel: float = 0.1
    origin_x: float = 0.0
    origin_y: float = 0.0

    def world_to_grid(self, point: Point2D) -> Optional[Tuple[int, int]]:
        """Return (row, col) or None if out of bounds."""
        col = int(
            math.floor(
                ((point[0] - self.origin_x) / self.meters_per_pixel) + self.width / 2.0
            )
        )
        row = int(
            math.floor(
                ((self.origin_y - point[1]) / self.meters_per_pixel) + self.height / 2.0
            )
        )
        if 0 <= row < self.height and 0 <= col < self.width:
            return (row, col)
        return None


@dataclass
class FrameOverlayData:
    """Per-frame data needed to draw the overlay."""

    pose: Point3D
    yaw: float
    waypoints: List[Point2D]
    active_skill: Optional[str] = None
    grid_map: Optional[np.ndarray] = None


@dataclass
class TrajectoryVideoOverlay:
    """Render an episode video with first-person and grid-map overlays."""

    camera: CameraParams = field(default_factory=CameraParams)
    grid_map_params: GridMapParams = field(default_factory=GridMapParams)
    grid_panel_size: int = 400
    fp_enabled: bool = True
    grid_enabled: bool = True
    grid_egocentric: bool = True
    history_length: Optional[int] = None

    global_route: List[Tuple[float, float, float]] = field(default_factory=list)
    frame_data: Dict[int, FrameOverlayData] = field(default_factory=dict)
    _last_grid_map: Optional[np.ndarray] = None
    _bounds: Optional[Tuple[float, float, float, float]] = None

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def set_global_route(self, route_points: Sequence[Sequence[float]]) -> None:
        """Set the global reference route as a list of [x, y] or [x, y, z]."""
        self.global_route = [
            (float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0)
            for p in route_points
        ]
        self._bounds = self._compute_bounds()

    def add_step(
        self,
        step: int,
        pose: Any,
        waypoints: Optional[Sequence[Any]] = None,
        active_skill: Optional[str] = None,
        grid_map: Optional[np.ndarray] = None,
        z: Optional[float] = None,
    ) -> None:
        """Record overlay data for a simulator step.

        ``pose`` may have ``.x``, ``.y``, ``.yaw`` and optionally ``.z``
        attributes, or be a sequence. ``waypoints`` items are treated the same
        way but only their (x, y) is used.
        """
        p = _to_pose3d(pose, z=z)
        if grid_map is not None:
            self._last_grid_map = grid_map.copy()
        self.frame_data[int(step)] = FrameOverlayData(
            pose=p,
            yaw=float(getattr(pose, "yaw", 0.0)),
            waypoints=[_to_point2d(wp) for wp in (waypoints or [])],
            active_skill=active_skill,
            grid_map=self._last_grid_map,
        )

    # ------------------------------------------------------------------
    # Public rendering
    # ------------------------------------------------------------------

    def render_video(
        self,
        frames_dir: Path,
        out_path: Path,
        fps: int = 10,
    ) -> Optional[Path]:
        """Render the side-by-side first-person + grid-map video."""
        if imageio is None:
            print("[overlay] imageio not available, skipping overlay video", flush=True)
            return None

        frame_paths = self._collect_frame_paths(frames_dir)
        if not frame_paths:
            print(f"[overlay] no frames found in {frames_dir}", flush=True)
            return None

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._bounds = self._compute_bounds()
        first_data = self.frame_data.get(frame_paths[0][0]) if frame_paths else None
        cam_z = (
            float(self.camera.height_m)
            if float(self.camera.height_m) > 0.0 and first_data is not None
            else (float(first_data.pose[2]) if first_data is not None else None)
        )
        print(
            f"[overlay] render_video frames={len(frame_paths)} "
            f"grid_egocentric={self.grid_egocentric} "
            f"camera_height_m={self.camera.height_m} "
            f"first_frame_cam_z={cam_z}",
            flush=True,
        )

        writer = imageio.get_writer(str(out_path), fps=fps)
        history: List[Point2D] = []
        for step, path in frame_paths:
            frame = _load_frame(path)
            if frame is None:
                continue
            data = self.frame_data.get(step)
            if data is not None:
                history.append((data.pose[0], data.pose[1]))
                if self.history_length is not None:
                    history = history[-self.history_length :]
            overlayed = self._render_side_by_side(frame, step, data, history)
            writer.append_data(overlayed)
        writer.close()
        print(f"[overlay] wrote {out_path}", flush=True)
        return out_path

    def render_grid_video(
        self,
        frames_dir: Path,
        out_path: Path,
        fps: int = 10,
    ) -> Optional[Path]:
        """Render only the 400x400 grid-map panel video."""
        if imageio is None:
            print("[overlay] imageio not available, skipping grid video", flush=True)
            return None

        frame_paths = self._collect_frame_paths(frames_dir)
        if not frame_paths:
            print(f"[overlay] no frames found in {frames_dir}", flush=True)
            return None

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._bounds = self._compute_bounds()

        writer = imageio.get_writer(str(out_path), fps=fps)
        history: List[Point2D] = []
        for step, path in frame_paths:
            data = self.frame_data.get(step)
            if data is not None:
                history.append((data.pose[0], data.pose[1]))
                if self.history_length is not None:
                    history = history[-self.history_length :]
            panel = self._render_grid_panel(step, data, history)
            writer.append_data(panel)
        writer.close()
        print(f"[overlay] wrote {out_path}", flush=True)
        return out_path

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def _render_side_by_side(
        self,
        frame: np.ndarray,
        step: int,
        data: Optional[FrameOverlayData],
        history: Sequence[Point2D],
    ) -> np.ndarray:
        if self.fp_enabled:
            frame = self._draw_first_person_overlay(frame, data)
        grid_panel = self._render_grid_panel(step, data, history)

        h = frame.shape[0]
        panel_h = grid_panel.shape[0]
        if panel_h != h:
            grid_panel = np.asarray(
                Image.fromarray(grid_panel).resize((self.grid_panel_size, h)),
                dtype=np.uint8,
            )

        combined = np.concatenate([frame, grid_panel], axis=1)
        return combined

    def _render_grid_panel(
        self,
        step: int,
        data: Optional[FrameOverlayData],
        history: Sequence[Point2D],
    ) -> np.ndarray:
        if self.grid_egocentric and data is not None:
            return self._render_grid_panel_egocentric(step, data, history)

        grid = self._grid_map_to_color(data.grid_map if data is not None else None)
        img = Image.fromarray(grid)
        draw = ImageDraw.Draw(img)

        # Global route.
        self._draw_curve_on_grid(draw, self.global_route, (34, 197, 94), width=2)

        # Robot history.
        if len(history) >= 2:
            self._draw_curve_on_grid(draw, history, (59, 130, 246), width=2)

        # VLN waypoints.
        if data is not None and len(data.waypoints) >= 2:
            self._draw_curve_on_grid(draw, data.waypoints, (239, 68, 68), width=2)
            for pt in data.waypoints:
                self._draw_dot_on_grid(draw, pt, (239, 68, 68), radius=3)

        # Current robot position.
        if data is not None:
            self._draw_dot_on_grid(draw, (data.pose[0], data.pose[1]), (6, 182, 212), radius=5)
            yaw = data.yaw
            tip = (
                data.pose[0] + 0.8 * math.cos(yaw),
                data.pose[1] + 0.8 * math.sin(yaw),
            )
            self._draw_line_on_grid(draw, (data.pose[0], data.pose[1]), tip, (6, 182, 212), width=2)

        # Label.
        label = f"step={step}"
        if data is not None and data.active_skill:
            label += f" {data.active_skill}"
        draw.text((6, 6), label, fill=(255, 255, 255))

        return np.asarray(img, dtype=np.uint8)

    def _render_grid_panel_egocentric(
        self,
        step: int,
        data: FrameOverlayData,
        history: Sequence[Point2D],
    ) -> np.ndarray:
        """Render a robot-centric grid panel: robot at center, forward up."""
        size = self.grid_panel_size
        mpp = self.grid_map_params.meters_per_pixel
        cx = cy = size / 2.0
        rx, ry = data.pose[0], data.pose[1]
        yaw = data.yaw
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        # Sample the world-aligned grid map into an egocentric panel.
        base = self._grid_map_to_color(data.grid_map)
        panel = np.zeros((size, size, 3), dtype=np.uint8)
        for v in range(size):
            for u in range(size):
                x_local = (u - cx) * mpp
                y_local = -(v - cy) * mpp
                x_world = rx + x_local * sin_y + y_local * cos_y
                y_world = ry - x_local * cos_y + y_local * sin_y
                rc = self.grid_map_params.world_to_grid((x_world, y_world))
                if rc is not None:
                    panel[v, u] = base[rc[0], rc[1]]

        img = Image.fromarray(panel)
        draw = ImageDraw.Draw(img)

        def to_panel(pt: Point2D) -> Optional[Tuple[int, int]]:
            dx = float(pt[0]) - rx
            dy = float(pt[1]) - ry
            x_local = dx * sin_y - dy * cos_y
            y_local = dx * cos_y + dy * sin_y
            u = int(round(cx + x_local / mpp))
            v = int(round(cy - y_local / mpp))
            if 0 <= u < size and 0 <= v < size:
                return (u, v)
            return None

        def draw_curve(points: Sequence[Point2D], color: Tuple[int, int, int], width: int = 2) -> None:
            pixels = [to_panel(pt) for pt in points]
            visible = [p for p in pixels if p is not None]
            if len(visible) >= 2:
                draw.line(visible, fill=color, width=width)

        def draw_dot(pt: Point2D, color: Tuple[int, int, int], radius: int = 3) -> None:
            p = to_panel(pt)
            if p is None:
                return
            u, v = p
            draw.ellipse([(u - radius, v - radius), (u + radius, v + radius)], fill=color)

        # Global route.
        draw_curve(self.global_route, (34, 197, 94), width=2)

        # Robot history.
        if len(history) >= 2:
            draw_curve(history, (59, 130, 246), width=2)

        # VLN waypoints.
        if len(data.waypoints) >= 2:
            draw_curve(data.waypoints, (239, 68, 68), width=2)
            for pt in data.waypoints:
                draw_dot(pt, (239, 68, 68), radius=3)

        # Robot at center, forward arrow pointing up.
        center = (int(cx), int(cy))
        draw.ellipse(
            [(center[0] - 6, center[1] - 6), (center[0] + 6, center[1] + 6)],
            fill=(6, 182, 212),
            outline=(255, 255, 255),
            width=2,
        )
        # Forward arrow (up = robot forward).
        arrow_tip = (center[0], center[1] - 18)
        draw.line([center, arrow_tip], fill=(6, 182, 212), width=3)
        draw.polygon(
            [
                arrow_tip,
                (arrow_tip[0] - 5, arrow_tip[1] + 8),
                (arrow_tip[0] + 5, arrow_tip[1] + 8),
            ],
            fill=(6, 182, 212),
        )
        # Cross-hairs through center.
        draw.line([(center[0], 0), (center[0], size - 1)], fill=(80, 80, 80), width=1)
        draw.line([(0, center[1]), (size - 1, center[1])], fill=(80, 80, 80), width=1)

        # Label.
        label = f"step={step} EGO"
        if data.active_skill:
            label += f" {data.active_skill}"
        draw.text((6, 6), label, fill=(255, 255, 255))

        return np.asarray(img, dtype=np.uint8)

    def _draw_first_person_overlay(
        self,
        frame: np.ndarray,
        data: Optional[FrameOverlayData],
    ) -> np.ndarray:
        img = Image.fromarray(frame).convert("RGB")
        draw = ImageDraw.Draw(img)

        if data is None:
            return np.asarray(img, dtype=np.uint8)

        cam_pos = np.array(data.pose, dtype=float)
        yaw = data.yaw
        pitch = math.radians(self.camera.pitch_deg)

        # Global route.
        proj_global = self._project_points(self.global_route, cam_pos, yaw, pitch)
        self._draw_projected_curve(draw, proj_global, (34, 197, 94), width=2)

        # VLN waypoints.
        proj_waypoints = self._project_points(data.waypoints, cam_pos, yaw, pitch)
        self._draw_projected_curve(draw, proj_waypoints, (239, 68, 68), width=3)
        for pt in proj_waypoints:
            if pt is not None:
                self._draw_projected_dot(draw, pt, (239, 68, 68), radius=4)

        return np.asarray(img, dtype=np.uint8)

    # ------------------------------------------------------------------
    # First-person projection
    # ------------------------------------------------------------------

    def _project_points(
        self,
        points: Sequence[Any],
        cam_pos: np.ndarray,
        yaw: float,
        pitch: float,
    ) -> List[Optional[Tuple[int, int]]]:
        """Project world (x, y, z) points to image plane.

        Points may be 2D (x, y) or 3D (x, y, z). 2D points are projected onto
        the ground plane at z=0. The camera height is ``self.camera.height_m``
        when positive, otherwise ``cam_pos[2]``.
        """
        if len(points) == 0:
            return []

        # Camera axes in world frame: forward into scene, right, down.
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)

        forward = np.array([cos_y * cos_p, sin_y * cos_p, sin_p], dtype=float)
        right = np.array([sin_y, -cos_y, 0.0], dtype=float)
        # down = forward x right, so that image +y points downward in world.
        down = np.array([cos_y * sin_p, sin_y * sin_p, -cos_p], dtype=float)

        R = np.stack([right, down, forward], axis=0)  # world -> camera
        fx, fy, cx, cy = self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy

        # Use explicit camera height if provided, otherwise pose z.
        cam_center = cam_pos.copy()
        if float(self.camera.height_m) > 0.0:
            cam_center[2] = float(self.camera.height_m)

        result: List[Optional[Tuple[int, int]]] = []
        for pt in points:
            x = float(pt[0])
            y = float(pt[1])
            z = float(pt[2]) if len(pt) >= 3 else 0.0
            P_world = np.array([x, y, z], dtype=float)
            P_cam = R @ (P_world - cam_center)
            x_c, y_c, z_c = P_cam
            if z_c <= 0.1:
                result.append(None)
                continue
            u = int(round(fx * x_c / z_c + cx))
            v = int(round(fy * y_c / z_c + cy))
            if 0 <= u < self.camera.width and 0 <= v < self.camera.height:
                result.append((u, v))
            else:
                result.append(None)
        return result

    @staticmethod
    def _draw_projected_curve(
        draw: ImageDraw.Draw,
        projected: Sequence[Optional[Tuple[int, int]]],
        color: Tuple[int, int, int],
        width: int = 2,
    ) -> None:
        visible = [p for p in projected if p is not None]
        if len(visible) >= 2:
            draw.line(visible, fill=color, width=width)

    @staticmethod
    def _draw_projected_dot(
        draw: ImageDraw.Draw,
        point: Tuple[int, int],
        color: Tuple[int, int, int],
        radius: int = 3,
    ) -> None:
        x, y = point
        draw.ellipse(
            [(x - radius, y - radius), (x + radius, y + radius)],
            fill=color,
        )

    # ------------------------------------------------------------------
    # Grid-map drawing helpers
    # ------------------------------------------------------------------

    def _grid_map_to_color(self, grid_map: Optional[np.ndarray]) -> np.ndarray:
        """Convert frontier grid uint8 values to RGB image, resize to panel size."""
        size = self.grid_panel_size
        if grid_map is None:
            return np.zeros((size, size, 3), dtype=np.uint8)

        grid = np.asarray(grid_map, dtype=np.uint8)
        palette = np.array(
            [
                [45, 45, 45],    # unknown
                [235, 235, 235], # free
                [20, 20, 20],    # occupied
            ],
            dtype=np.uint8,
        )
        image = palette[np.clip(grid, 0, 2)]
        if image.shape[0] != size or image.shape[1] != size:
            image = np.asarray(
                Image.fromarray(image).resize((size, size), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
        return image

    def _draw_curve_on_grid(
        self,
        draw: ImageDraw.Draw,
        points: Sequence[Point2D],
        color: Tuple[int, int, int],
        width: int = 2,
    ) -> None:
        pixels: List[Tuple[int, int]] = []
        for pt in points:
            rc = self.grid_map_params.world_to_grid(pt)
            if rc is not None:
                pixels.append((rc[1], rc[0]))  # PIL uses (col, row)
        if len(pixels) >= 2:
            draw.line(pixels, fill=color, width=width)

    def _draw_line_on_grid(
        self,
        draw: ImageDraw.Draw,
        a: Point2D,
        b: Point2D,
        color: Tuple[int, int, int],
        width: int = 2,
    ) -> None:
        a_rc = self.grid_map_params.world_to_grid(a)
        b_rc = self.grid_map_params.world_to_grid(b)
        if a_rc is not None and b_rc is not None:
            draw.line([(a_rc[1], a_rc[0]), (b_rc[1], b_rc[0])], fill=color, width=width)

    def _draw_dot_on_grid(
        self,
        draw: ImageDraw.Draw,
        point: Point2D,
        color: Tuple[int, int, int],
        radius: int = 3,
    ) -> None:
        rc = self.grid_map_params.world_to_grid(point)
        if rc is None:
            return
        col, row = rc[1], rc[0]
        draw.ellipse(
            [(col - radius, row - radius), (col + radius, row + radius)],
            fill=color,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_frame_paths(self, frames_dir: Path) -> List[Tuple[int, Path]]:
        frames_dir = Path(frames_dir)
        if not frames_dir.is_dir():
            return []
        paths: List[Tuple[int, Path]] = []
        for path in frames_dir.glob("front_*.jpg"):
            try:
                step = int(path.stem.split("_")[-1])
                paths.append((step, path))
            except ValueError:
                continue
        paths.sort(key=lambda item: item[0])
        return paths

    def _compute_bounds(self) -> Tuple[float, float, float, float]:
        points = list(self.global_route)
        for data in self.frame_data.values():
            points.append((data.pose[0], data.pose[1]))
            points.extend(data.waypoints)
        if not points:
            return (-10.0, -10.0, 10.0, 10.0)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        padding = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.05 + 0.5
        return (min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding)


def _to_point2d(obj: Any) -> Point2D:
    if hasattr(obj, "x") and hasattr(obj, "y"):
        return (float(obj.x), float(obj.y))
    if isinstance(obj, (list, tuple, np.ndarray)) and len(obj) >= 2:
        return (float(obj[0]), float(obj[1]))
    raise ValueError(f"Cannot convert {type(obj).__name__} to 2D point")


def _to_pose3d(obj: Any, z: Optional[float] = None) -> Point3D:
    if hasattr(obj, "x") and hasattr(obj, "y"):
        x = float(obj.x)
        y = float(obj.y)
        z_val = float(getattr(obj, "z", z if z is not None else 0.0))
        return (x, y, z_val)
    if isinstance(obj, (list, tuple, np.ndarray)) and len(obj) >= 2:
        x = float(obj[0])
        y = float(obj[1])
        z_val = float(obj[2]) if len(obj) >= 3 else (z if z is not None else 0.0)
        return (x, y, z_val)
    raise ValueError(f"Cannot convert {type(obj).__name__} to 3D pose")
