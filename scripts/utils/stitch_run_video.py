#!/usr/bin/env python3
"""Stitch all frames from a sequential workflow run into a single video.

Usage:
    python scripts/utils/stitch_run_video.py [RUN_DIR]

If RUN_DIR is omitted, the most recent directory under
``out/runs/run_uninavid_then_socialnav`` is used.

The script walks through step subdirectories (e.g. ``01_uninavid_indoor_exit``,
``02_socialnav_route_following``), collects every ``frame_*.jpg`` under their
``frames/`` folders, sorts them by step order and frame number, and feeds them
to ffmpeg to produce ``<RUN_DIR>/stitched_video.mp4``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def find_latest_run(root: Path) -> Path:
    """Return the most recently modified run directory under root."""
    candidates = [p for p in root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"no run directories found under {root}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def collect_frames(run_dir: Path) -> list[Path]:
    """Collect frame paths from all step subdirectories, sorted by step/frame."""
    step_dirs = sorted(p for p in run_dir.iterdir() if p.is_dir())
    frame_re = re.compile(r"frame_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

    all_frames: list[tuple[int, int, Path]] = []
    for step_index, step_dir in enumerate(step_dirs):
        for frame_path in step_dir.rglob("*"):
            if not frame_path.is_file():
                continue
            match = frame_re.search(frame_path.name)
            if not match:
                continue
            frame_number = int(match.group(1))
            all_frames.append((step_index, frame_number, frame_path))

    all_frames.sort(key=lambda item: (item[0], item[1]))
    return [frame for _, _, frame in all_frames]


def build_video(frame_paths: list[Path], output_path: Path, fps: float = 5.0) -> None:
    """Use ffmpeg concat demuxer to build a video from a list of image files."""
    if not frame_paths:
        print("no frames to stitch", file=sys.stderr)
        sys.exit(1)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False
    ) as list_file:
        for frame_path in frame_paths:
            # ffmpeg concat demuxer requires absolute paths with forward slashes.
            escaped = str(frame_path.resolve()).replace("'", "'\\''")
            list_file.write(f"file '{escaped}'\n")
            list_file.write(f"duration {1.0 / fps:.6f}\n")
        # Repeat the last frame's path so ffmpeg knows its duration.
        last_escaped = str(frame_paths[-1].resolve()).replace("'", "'\\''")
        list_file.write(f"file '{last_escaped}'\n")
        list_path = Path(list_file.name)

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_path),
            "-vsync", "vfr",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-crf", "23",
            "-preset", "medium",
            str(output_path),
        ]
        print(f"[stitch] writing {len(frame_paths)} frames to {output_path}")
        subprocess.run(cmd, check=True)
    finally:
        list_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stitch workflow run frames into a single video."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="Workflow run directory (default: latest under out/runs/run_uninavid_then_socialnav)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=5.0,
        help="Output video frame rate (default: 5.0)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output video path (default: <RUN_DIR>/stitched_video.mp4)",
    )
    args = parser.parse_args()

    if args.run_dir is None:
        root = Path(__file__).resolve().parents[2] / "out" / "runs" / "run_uninavid_then_socialnav"
        run_dir = find_latest_run(root)
    else:
        run_dir = args.run_dir

    if not run_dir.exists():
        print(f"run directory not found: {run_dir}", file=sys.stderr)
        return 1

    output_path = args.output or run_dir / "stitched_video.mp4"

    print(f"[stitch] run dir: {run_dir}")
    frame_paths = collect_frames(run_dir)
    print(f"[stitch] collected {len(frame_paths)} frames")
    build_video(frame_paths, output_path, fps=args.fps)
    print(f"[stitch] done: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
