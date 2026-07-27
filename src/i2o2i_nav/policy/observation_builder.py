"""Build policy-specific observation inputs."""

from __future__ import annotations

from typing import Any, Dict

from i2o2i_nav.common.types import Observation, PolicyRequest
from i2o2i_nav.policy.adapters.uninavid import image_to_base64


def build_uninavid_inputs(request: PolicyRequest, config: Dict[str, Any]) -> Dict[str, Any]:
    if request.observation is None:
        raise ValueError("missing observation")
    instruction = request.instruction or config.get("default_instruction", "go forward")
    template = config.get("extra", {}).get("instruction_template", "{instruction}")
    instruction = template.format(instruction=instruction)
    return {
        "image": image_to_base64(request.observation.rgb_front),
        "instruction": instruction,
        "temperature": float(config.get("temperature", 0.5)),
    }


def build_socialnav_inputs(request: PolicyRequest, config: Dict[str, Any]) -> Dict[str, Any]:
    if request.observation is None:
        raise ValueError("missing observation")
    if request.target_xy is None:
        raise ValueError("missing target_xy")
    pose = request.observation.pose
    return {
        "image": image_to_base64(request.observation.rgb_front),
        "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw},
        "target": {"x": request.target_xy[0], "y": request.target_xy[1]},
        "step_scale": float(config.get("step_scale", 0.3)),
    }
