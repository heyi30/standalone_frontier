"""Skill-specific types and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from i2o2i_nav.common.types import FailureType, Pose, PolicyRequest, PolicyResponse


@dataclass
class SkillConfig:
    """Runtime configuration for a skill adapter."""

    name: str
    skill_type: str
    server_url: str = ""
    timeout_sec: float = 30.0
    reset_on_episode: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NormalizedSkillOutput:
    """Unified skill output after adapter normalization."""

    action_commands: List[str] = field(default_factory=list)
    action_magnitudes: List[float] = field(default_factory=list)
    waypoint_plan: List[Pose] = field(default_factory=list)
    stop: bool = False
    arrive_pred: float = 0.0
    confidence: float = 1.0
    reason: str = ""
    raw_output: Dict[str, Any] = field(default_factory=dict)
    service_error: str = ""

    def to_skill_response(self, latency_sec: float = 0.0) -> PolicyResponse:
        return PolicyResponse(
            action_commands=list(self.action_commands),
            action_magnitudes=list(self.action_magnitudes),
            waypoint_plan=list(self.waypoint_plan),
            stop=self.stop,
            arrive_pred=self.arrive_pred,
            confidence=self.confidence,
            reason=self.reason,
            latency_sec=latency_sec,
            service_error=self.service_error if self.service_error else None,
            raw_output=dict(self.raw_output),
        )
