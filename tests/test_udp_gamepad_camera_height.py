from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "tools" / "launch_isaac_udp_gamepad_camera.py"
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


def test_read_lidar_distance_uses_nearest_valid_depth() -> None:
    class FakeLidar:
        def get_current_frame(self) -> dict[str, list[list[float]]]:
            return {"depth": [[65535.0, 1.2], [0.0, 0.9]]}

    assert viewer.read_lidar_distance_m(FakeLidar(), max_range_m=10.0) == 0.9


def test_running_average_reports_mean_milliseconds() -> None:
    timing = viewer.RunningAverage()

    timing.add(0.010)
    timing.add(0.030)

    assert timing.mean_ms == pytest.approx(20.0)
