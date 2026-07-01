#!/usr/bin/env python3
"""Display raw BGR LiDAR frames sent by the Isaac Sim viewer."""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np


def _read_exact(size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = int(size)
    stream = sys.stdin.buffer
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Display raw BGR LiDAR frames from stdin")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--window-name", default="CameraBound2DLidar")
    parser.add_argument("--wait-ms", type=int, default=1)
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        raise SystemExit("width and height must be positive")

    frame_size = int(args.width) * int(args.height) * 3
    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_name, int(args.width), int(args.height))

    while True:
        raw = _read_exact(frame_size)
        if not raw:
            break
        image = np.frombuffer(raw, dtype=np.uint8).reshape((int(args.height), int(args.width), 3))
        cv2.imshow(args.window_name, image)
        key = cv2.waitKey(max(1, int(args.wait_ms))) & 0xFF
        if key in (27, ord("q")):
            break
        try:
            visible = cv2.getWindowProperty(args.window_name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 1.0
        if visible < 1.0:
            break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
