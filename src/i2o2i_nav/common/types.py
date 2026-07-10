"""Core data contracts for I2O2I-Nav."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ── Enums ──────────────────────────────────────────────────────────────────

class DomainState(str, Enum):
    INDOOR = "indoor"
    OUTDOOR = "outdoor"
    TRANSITION = "transition"
    SEMI_OUTDOOR = "semi_outdoor"
    UNKNOWN = "unknown"


class BuildingState(str, Enum):
    SOURCE_BUILDING = "source_building"
    TARGET_BUILDING = "target_building"
    OTHER_BUILDING = "other_building"
    UNKNOWN = "unknown"


class WorkflowPhase(str, Enum):
    EXIT_NAV = "exit_nav"
    OUTDOOR_ROUTE = "outdoor_route"
    ENTRANCE_GROUNDING = "entrance_grounding"
    POST_ENTRY_NAV = "post_entry_nav"
    FLOOR_TRANSITION = "floor_transition"
    RECOVERY = "recovery"
    DONE = "done"


class FailureType(str, Enum):
    NONE = "none"
    FALSE_EXIT = "false_exit"
    WRONG_ENTRANCE = "wrong_entrance"
    SKILL_STUCK = "skill_stuck"
    BLOCKED_PATH = "blocked_path"
    MAP_VISUAL_CONFLICT = "map_visual_conflict"
    OFF_NAVMESH = "off_navmesh"
    COLLISION = "collision"
    SERVICE_ERROR = "service_error"
    PRECONDITION_FAIL = "precondition_fail"
    TIMEOUT = "timeout"


class ControlMode(str, Enum):
    VELOCITY = "velocity"
    WAYPOINT = "waypoint"
    STOP = "stop"


# ── Geometry ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Pose:
    """2D navigation projection of the I2O2I world frame.

    The full I2O2I world convention follows the ROS / IsaacSim style:
      x = front, y = left, z = up
      roll around +x, pitch around +y, yaw around +z
      yaw = 0 -> facing +x, yaw = +pi/2 -> facing +y

    This class only carries the planar (x, y, yaw) subset used by the
    navigation policy and simulator API.  z / roll / pitch are passed
    separately through task configs, Observation.metadata, or future
    Pose6D types.
    """

    x: float = 0.0  # world forward coordinate, meters
    y: float = 0.0  # world left coordinate, meters
    yaw: float = 0.0  # radians, yaw around up; front = +x

    def distance_to(self, other: Pose | Tuple[float, float]) -> float:
        if isinstance(other, tuple):
            ox, oy = other
        else:
            ox, oy = other.x, other.y
        return float(np.hypot(self.x - ox, self.y - oy))

    def to_dict(self) -> Dict[str, float]:
        return {"x": self.x, "y": self.y, "yaw": self.yaw}

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "Pose":
        return cls(x=float(data["x"]), y=float(data["y"]), yaw=float(data["yaw"]))


# ── Observations & Control ───────────────────────────────────────────────────

@dataclass
class Observation:
    """A single agent observation."""

    rgb_front: np.ndarray  # H x W x 3, uint8 RGB
    pose: Pose
    step: int = 0
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "Observation":
        return Observation(
            rgb_front=self.rgb_front.copy(),
            pose=Pose(self.pose.x, self.pose.y, self.pose.yaw),
            step=self.step,
            timestamp=self.timestamp,
            metadata=dict(self.metadata),
        )


@dataclass
class ControlCommand:
    """Unified low-level control command."""

    mode: ControlMode = ControlMode.STOP
    v: float = 0.0  # linear velocity (m/s) or waypoint distance
    w: float = 0.0  # angular velocity (rad/s) or waypoint angle
    target_pose: Optional[Pose] = None  # for waypoint mode
    stop: bool = False

    @classmethod
    def stop_cmd(cls) -> "ControlCommand":
        return cls(mode=ControlMode.STOP, stop=True)

    @classmethod
    def velocity_cmd(cls, v: float, w: float) -> "ControlCommand":
        return cls(mode=ControlMode.VELOCITY, v=v, w=w)

    @classmethod
    def waypoint_cmd(cls, target: Pose) -> "ControlCommand":
        return cls(mode=ControlMode.WAYPOINT, target_pose=target)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "v": self.v,
            "w": self.w,
            "target_pose": self.target_pose.to_dict() if self.target_pose else None,
            "stop": self.stop,
        }


# ── Location & Task State ────────────────────────────────────────────────────

@dataclass
class LocationState:
    """Estimated agent location across indoor/outdoor interfaces."""

    domain_state: DomainState = DomainState.UNKNOWN
    building_state: BuildingState = BuildingState.UNKNOWN
    floor_state: str = "unknown"
    place_state: str = "unknown"
    workflow_phase: WorkflowPhase = WorkflowPhase.EXIT_NAV
    confidence: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_state": self.domain_state.value if isinstance(self.domain_state, DomainState) else self.domain_state,
            "building_state": self.building_state.value if isinstance(self.building_state, BuildingState) else self.building_state,
            "floor_state": self.floor_state,
            "place_state": self.place_state,
            "workflow_phase": self.workflow_phase.value if isinstance(self.workflow_phase, WorkflowPhase) else self.workflow_phase,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LocationState":
        def _enum(enum_cls, value, default):
            try:
                return enum_cls(value) if value is not None else enum_cls(default)
            except (ValueError, TypeError):
                return enum_cls(default)

        return cls(
            domain_state=_enum(DomainState, data.get("domain_state"), "unknown"),
            building_state=_enum(BuildingState, data.get("building_state"), "unknown"),
            floor_state=data.get("floor_state", "unknown"),
            place_state=data.get("place_state", "unknown"),
            workflow_phase=_enum(WorkflowPhase, data.get("workflow_phase"), "exit_nav"),
            confidence=float(data.get("confidence", 0.0)),
            evidence=dict(data.get("evidence", {})),
        )


# ── Policy Interface ─────────────────────────────────────────────────────────

@dataclass
class PolicyRequest:
    """Unified request to a navigation policy."""

    instruction: str = ""
    observation: Optional[Observation] = None
    location_state: Optional[LocationState] = None
    route_segment: List[Pose] = field(default_factory=list)
    target_xy: Optional[Tuple[float, float]] = None
    target_building: str = ""
    target_poi: str = ""
    memory_summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyResponse:
    """Unified response from a navigation policy."""

    action_commands: List[str] = field(default_factory=list)
    action_magnitudes: List[float] = field(default_factory=list)
    waypoint_plan: List[Pose] = field(default_factory=list)
    stop: bool = False
    arrive_pred: float = 0.0
    confidence: float = 1.0
    reason: str = ""
    latency_sec: float = 0.0
    service_error: Optional[str] = None
    raw_output: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.service_error is None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_commands": self.action_commands,
            "action_magnitudes": self.action_magnitudes,
            "waypoint_plan": [p.to_dict() for p in self.waypoint_plan],
            "stop": self.stop,
            "arrive_pred": self.arrive_pred,
            "confidence": self.confidence,
            "reason": self.reason,
            "latency_sec": self.latency_sec,
            "service_error": self.service_error,
            "raw_output": self.raw_output,
            "metadata": self.metadata,
        }


def _warn_deprecated_alias(old_name: str, new_name: str) -> None:
    """Emit a deprecation warning for a renamed type alias."""
    import warnings

    warnings.warn(
        f"{old_name} is deprecated and will be removed in a future release; "
        f"use {new_name} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


@dataclass
class SkillRequest(PolicyRequest):
    """Deprecated alias for :class:`PolicyRequest`."""

    def __post_init__(self) -> None:
        _warn_deprecated_alias("SkillRequest", "PolicyRequest")


@dataclass
class SkillResponse(PolicyResponse):
    """Deprecated alias for :class:`PolicyResponse`."""

    def __post_init__(self) -> None:
        _warn_deprecated_alias("SkillResponse", "PolicyResponse")


# ── Task Specification ───────────────────────────────────────────────────────

@dataclass
class I2O2ITaskSpec:
    """High-level task specification."""

    episode_id: str = ""
    level: str = "L3_I2O2I_FULL"  # L1_EXITNAV | L2_ENTRANCENAV | L3_I2O2I_FULL
    instruction: str = ""
    start_pose: Pose = field(default_factory=Pose)
    source_building: str = ""
    target_building: str = ""
    target_poi: str = ""
    final_indoor_goal: str = ""
    scene_id: str = ""
    assets: Dict[str, Any] = field(default_factory=dict)
    success_thresholds: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "I2O2ITaskSpec":
        return cls(
            episode_id=data.get("episode_id", ""),
            level=data.get("level", "L3_I2O2I_FULL"),
            instruction=data.get("instruction", ""),
            start_pose=Pose.from_dict(data.get("start_pose", {})),
            source_building=data.get("source_building", ""),
            target_building=data.get("target_building", ""),
            target_poi=data.get("target_poi", ""),
            final_indoor_goal=data.get("final_indoor_goal", ""),
            scene_id=data.get("scene_id", ""),
            assets=dict(data.get("assets", {})),
            success_thresholds=dict(data.get("success_thresholds", {})),
            metadata=dict(data.get("metadata", {})),
        )


# ── Workflow Interface ───────────────────────────────────────────────────────

@dataclass
class TransitionVerdict:
    """Decision from TransitionVerifier."""

    can_switch: bool = False
    current_completed: bool = False
    next_precondition_ok: bool = False
    confidence: float = 0.0
    missing_evidence: List[str] = field(default_factory=list)
    failure_type: FailureType = FailureType.NONE
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "can_switch": self.can_switch,
            "current_completed": self.current_completed,
            "next_precondition_ok": self.next_precondition_ok,
            "confidence": self.confidence,
            "missing_evidence": self.missing_evidence,
            "failure_type": self.failure_type.value,
            "reason": self.reason,
        }


@dataclass
class WorkflowResult:
    """Result of one workflow step."""

    workflow_name: str = ""
    skill_name: str = ""
    skill_request: Optional[PolicyRequest] = None
    skill_response: Optional[PolicyResponse] = None
    control_command: Optional[ControlCommand] = None
    progress: float = 0.0
    completion_candidate: bool = False
    failure_type: FailureType = FailureType.NONE
    recovery_hint: str = ""
    memory_updates: Dict[str, Any] = field(default_factory=dict)


# ── Agent Decisions ──────────────────────────────────────────────────────────

@dataclass
class ManagerDecision:
    """High-level decision from Kimi / router."""

    action: str = "continue"  # continue | switch | verify | recover | stop
    selected_workflow: Optional[WorkflowPhase] = None
    selected_skill: Optional[str] = None
    reason: str = ""
    prompt_summary: str = ""
    decision_json: Dict[str, Any] = field(default_factory=dict)


# ── Metrics / Trace helpers ──────────────────────────────────────────────────

@dataclass
class EpisodeSummary:
    """Summary metrics for one episode."""

    episode_id: str = ""
    success: bool = False
    end_to_end_success: bool = False
    exit_success: bool = False
    outdoor_arrival: bool = False
    entrance_success: bool = False
    post_entry_success: bool = False
    false_transition_count: int = 0
    wrong_entrance_count: int = 0
    skill_mismatch_count: int = 0
    recovery_count: int = 0
    recovery_success_count: int = 0
    collision_count: int = 0
    off_navmesh_count: int = 0
    num_steps: int = 0
    num_skill_calls: int = 0
    total_skill_latency_sec: float = 0.0
    failure_type: FailureType = FailureType.NONE
    trace_path: str = ""
    report_path: str = ""
    task_plan_version: int = 0
    completed_subtasks: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "success": self.success,
            "end_to_end_success": self.end_to_end_success,
            "exit_success": self.exit_success,
            "outdoor_arrival": self.outdoor_arrival,
            "entrance_success": self.entrance_success,
            "post_entry_success": self.post_entry_success,
            "false_transition_count": self.false_transition_count,
            "wrong_entrance_count": self.wrong_entrance_count,
            "skill_mismatch_count": self.skill_mismatch_count,
            "recovery_count": self.recovery_count,
            "recovery_success_count": self.recovery_success_count,
            "collision_count": self.collision_count,
            "off_navmesh_count": self.off_navmesh_count,
            "num_steps": self.num_steps,
            "num_skill_calls": self.num_skill_calls,
            "total_skill_latency_sec": self.total_skill_latency_sec,
            "failure_type": self.failure_type.value,
            "trace_path": self.trace_path,
            "report_path": self.report_path,
            "task_plan_version": self.task_plan_version,
            "completed_subtasks": self.completed_subtasks,
            "metadata": self.metadata,
        }
