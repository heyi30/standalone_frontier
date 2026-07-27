from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "tools" / "launch_isaac_udp_gamepad_camera.py"
SPEC = importlib.util.spec_from_file_location("launch_isaac_udp_gamepad_camera", SCRIPT_PATH)
assert SPEC is not None
viewer = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = viewer
SPEC.loader.exec_module(viewer)


def test_camera_z_correction_uses_lidar_distance_and_mount_offset() -> None:
    correction = viewer.compute_camera_z_correction(
        lidar_distance_m=0.6,
        mount_offset_m=0.2,
        target_height_m=1.0,
        deadzone_m=0.05,
        correction_ratio=0.1,
    )

    assert correction == pytest.approx(0.02)


def test_camera_z_correction_respects_deadzone() -> None:
    correction = viewer.compute_camera_z_correction(
        lidar_distance_m=0.76,
        mount_offset_m=0.2,
        target_height_m=1.0,
        deadzone_m=0.05,
        correction_ratio=0.1,
    )

    assert correction == 0.0


def test_camera_z_correction_moves_down_when_camera_is_too_high() -> None:
    correction = viewer.compute_camera_z_correction(
        lidar_distance_m=1.0,
        mount_offset_m=0.2,
        target_height_m=1.0,
        deadzone_m=0.05,
        correction_ratio=0.1,
    )

    assert correction == pytest.approx(-0.02)


def test_ground_probe_origin_uses_pose_and_mount_offset() -> None:
    class FakePose:
        def get_pos_rot(self) -> tuple[list[float], list[float]]:
            return [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]

    origin = viewer.ground_probe_origin(FakePose(), mount_offset_m=0.5)
    assert origin == pytest.approx([1.0, 2.0, 2.5])


def test_raycast_down_distance_returns_hit_distance_and_path() -> None:
    class FakeSceneQuery:
        def raycast_closest(self, origin, direction, max_range):
            return {"hit": True, "distance": 0.6, "rigidBody": "/World/Ground"}

    distance_m, hit_path = viewer.raycast_down_distance(
        [0.0, 0.0, 1.0], max_range_m=10.0, scene_query=FakeSceneQuery()
    )
    assert distance_m == pytest.approx(0.6)
    assert hit_path == "/World/Ground"


def test_raycast_down_distance_returns_none_when_no_hit() -> None:
    class FakeSceneQuery:
        def raycast_closest(self, origin, direction, max_range):
            return {"hit": False}

    distance_m, hit_path = viewer.raycast_down_distance(
        [0.0, 0.0, 1.0], max_range_m=10.0, scene_query=FakeSceneQuery()
    )
    assert distance_m is None
    assert hit_path is None


def test_update_camera_z_from_ground_probe_returns_distance_and_applies_z_only() -> None:
    class FakeSceneQuery:
        def raycast_closest(self, origin, direction, max_range):
            return {"hit": True, "distance": 0.6, "rigidBody": "/World/Ground"}

    class FakePose:
        def __init__(self) -> None:
            self.pos = [3.0, 4.0, 0.5]

        def get_pos_rot(self) -> tuple[list[float], list[float]]:
            return self.pos[:], [0.0, 0.0, 0.0]

        def set_pos(self, x: float, y: float, z: float) -> None:
            self.pos = [x, y, z]

    pose = FakePose()
    update = viewer.update_camera_z_from_ground_probe(
        pose,
        {
            "max_range_m": 10.0,
            "mount_offset_m": 0.2,
            "target_height_m": 1.0,
            "deadzone_m": 0.05,
            "correction_ratio": 0.1,
        },
        scene_query=FakeSceneQuery(),
    )

    assert update.distance_m == pytest.approx(0.6)
    assert update.correction_m == pytest.approx(0.02)
    assert update.applied is True
    assert pose.pos == pytest.approx([3.0, 4.0, 0.52])


def test_running_average_reports_mean_milliseconds() -> None:
    timing = viewer.RunningAverage()

    timing.add(0.010)
    timing.add(0.030)

    assert timing.mean_ms == pytest.approx(20.0)
