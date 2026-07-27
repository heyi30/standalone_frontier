#!/usr/bin/env python3
"""Smoke test for SocialNav and UniNaVid HTTP skills.

Sends a synthetic image to each running service and checks that the response
is well-formed and contains no service error. This verifies the skill can be
called independently without IsaacSim.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

project_root = Path(__file__).resolve().parents[2]
src_root = project_root / "src"
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

from i2o2i_nav.policy.adapters.socialnav import SocialNavPolicy
from i2o2i_nav.policy.adapters.uninavid import UniNaVidPolicy
from i2o2i_nav.common.types import Observation, Pose, PolicyRequest


def make_rgb_image(height: int = 480, width: int = 640) -> np.ndarray:
    """Create a synthetic indoor-like RGB image."""
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    # Add some vertical lines to look like a corridor.
    img[:, ::40] = 80
    img[:, 1::40] = 180
    return img


def test_socialnav(server_url: str = "http://127.0.0.1:8000") -> bool:
    skill = SocialNavPolicy({"server_url": server_url, "timeout_sec": 30.0, "step_scale": 1.0})
    request = PolicyRequest(
        instruction="Follow the outdoor route to the destination.",
        observation=Observation(rgb_front=make_rgb_image(), pose=Pose(-716.5, 480.0, 1.22), step=0),
        target_xy=(-608.483, 527.874),
    )
    response = skill.act(request)
    print(f"[SocialNav] ok={response.ok}, stop={response.stop}, waypoints={len(response.waypoint_plan)}, reason={response.reason}")
    if response.service_error:
        print(f"[SocialNav] ERROR: {response.service_error}")
        return False
    if not response.waypoint_plan:
        print("[SocialNav] WARNING: no waypoints returned")
    else:
        first = response.waypoint_plan[0]
        print(f"[SocialNav] first waypoint: ({first.x:.2f}, {first.y:.2f})")
    return True


def test_uninavid(server_url: str = "http://127.0.0.1:8020") -> bool:
    skill = UniNaVidPolicy({"server_url": server_url, "timeout_sec": 30.0})
    request = PolicyRequest(
        instruction="Find the outdoor exit and go outside.",
        observation=Observation(rgb_front=make_rgb_image(), pose=Pose(-711.2, 473.5, 2.36), step=0),
        target_xy=(-717.004, 480.969),
    )
    response = skill.act(request)
    print(f"[UniNaVid] ok={response.ok}, stop={response.stop}, actions={response.action_commands}, reason={response.reason}")
    if response.service_error:
        print(f"[UniNaVid] ERROR: {response.service_error}")
        return False
    if not response.action_commands:
        print("[UniNaVid] WARNING: no actions returned")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test VLN skills")
    parser.add_argument("--socialnav-url", default="http://127.0.0.1:8000")
    parser.add_argument("--uninavid-url", default="http://127.0.0.1:8020")
    parser.add_argument("--only", choices=["socialnav", "uninavid"], default=None)
    args = parser.parse_args()

    ok = True
    if args.only is None or args.only == "socialnav":
        ok = test_socialnav(args.socialnav_url) and ok
    if args.only is None or args.only == "uninavid":
        ok = test_uninavid(args.uninavid_url) and ok

    if ok:
        print("\n[smoke] all skill smoke tests passed")
        return 0
    print("\n[smoke] some skill smoke tests failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
