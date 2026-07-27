"""Normalize different skill outputs to a common format."""

from __future__ import annotations

from typing import Any, Dict

from i2o2i_nav.common.types import Pose, PolicyResponse
from i2o2i_nav.policy.types import NormalizedSkillOutput


def normalize(response: PolicyResponse, current_pose: Pose) -> NormalizedSkillOutput:
    """Convert a PolicyResponse into a NormalizedSkillOutput.

    Preserves both action_commands and waypoint_plan where present.
    """
    out = NormalizedSkillOutput(
        action_commands=list(response.action_commands),
        action_magnitudes=list(response.action_magnitudes),
        waypoint_plan=list(response.waypoint_plan),
        stop=response.stop,
        arrive_pred=response.arrive_pred,
        confidence=response.confidence,
        reason=response.reason,
        raw_output=dict(response.raw_output),
        service_error=response.service_error or "",
    )
    # Derive stop from commands if not already set.
    if not out.stop and out.action_commands:
        out.stop = any(a.lower() == "stop" for a in out.action_commands)
    return out


def first_navigable_target(response: PolicyResponse, current_pose: Pose) -> Pose:
    """Return the first actionable target pose from a skill response."""
    if response.waypoint_plan:
        return response.waypoint_plan[0]
    # For discrete actions, derive a small forward pose.
    if response.action_commands:
        cmd = response.action_commands[0].lower()
        if cmd == "forward":
            return Pose(current_pose.x + 0.5 * __import__("math").cos(current_pose.yaw),
                        current_pose.y + 0.5 * __import__("math").sin(current_pose.yaw),
                        current_pose.yaw)
        if cmd == "left":
            return Pose(current_pose.x, current_pose.y, current_pose.yaw + 0.3)
        if cmd == "right":
            return Pose(current_pose.x, current_pose.y, current_pose.yaw - 0.3)
    return Pose(current_pose.x, current_pose.y, current_pose.yaw)
