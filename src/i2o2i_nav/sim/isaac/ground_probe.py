"""Ground-probe height correction for IsaacSim ghost-camera rigs.

Keeps a free-flying camera at a configurable height above the nearest
surface by raycasting downward and applying a small proportional correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class GroundProbeUpdate:
    distance_m: float | None
    hit_path: str | None
    correction_m: float
    applied: bool


def compute_camera_z_correction(
    lidar_distance_m: float | None,
    mount_offset_m: float,
    target_height_m: float,
    deadzone_m: float,
    correction_ratio: float,
) -> float:
    if lidar_distance_m is None:
        return 0.0

    measured_camera_height_m = float(lidar_distance_m) + float(mount_offset_m)
    height_error_m = float(target_height_m) - measured_camera_height_m
    if abs(height_error_m) <= float(deadzone_m):
        return 0.0
    return height_error_m * float(correction_ratio)


def ground_probe_origin(pose: Any, mount_offset_m: float) -> list[float]:
    pos, _ = pose.get_pos_rot()
    return [float(pos[0]), float(pos[1]), float(pos[2]) - float(mount_offset_m)]


def raycast_down_distance(
    origin: list[float],
    max_range_m: float,
    scene_query: Any | None = None,
) -> tuple[float | None, str | None]:
    if scene_query is None:
        import omni.physx

        scene_query = omni.physx.get_physx_scene_query_interface()

    hit = scene_query.raycast_closest(
        (float(origin[0]), float(origin[1]), float(origin[2])),
        (0.0, 0.0, -1.0),
        float(max_range_m),
    )
    if not hit.get("hit"):
        return None, None
    hit_path = hit.get("rigidBody") or hit.get("collision") or hit.get("path")
    return float(hit["distance"]), str(hit_path) if hit_path else None


def update_camera_z_from_ground_probe(
    pose: Any,
    config: dict[str, Any],
    scene_query: Any | None = None,
) -> GroundProbeUpdate:
    origin = ground_probe_origin(pose, float(config["mount_offset_m"]))
    distance_m, hit_path = raycast_down_distance(origin, float(config["max_range_m"]), scene_query=scene_query)
    correction_m = compute_camera_z_correction(
        distance_m,
        mount_offset_m=float(config["mount_offset_m"]),
        target_height_m=float(config["target_height_m"]),
        deadzone_m=float(config["deadzone_m"]),
        correction_ratio=float(config["correction_ratio"]),
    )
    if abs(correction_m) <= 1e-9:
        return GroundProbeUpdate(
            distance_m=distance_m,
            hit_path=hit_path,
            correction_m=0.0,
            applied=False,
        )

    pos, _ = pose.get_pos_rot()
    pose.set_pos(pos[0], pos[1], pos[2] + correction_m)
    return GroundProbeUpdate(
        distance_m=distance_m,
        hit_path=hit_path,
        correction_m=correction_m,
        applied=True,
    )
