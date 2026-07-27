"""Planning and agent-brain data contracts for I2O2I-Nav."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.types import ControlCommand, LocationState, Pose, WorkflowPhase


@dataclass
class GroundedGoal:
    """A task goal grounded to map / POI semantics."""

    raw_instruction: str = ""
    target_name: str = ""
    target_type: str = ""  # poi | building | entrance | floor | outdoor_goal
    target_building: str = ""
    target_floor: str = ""
    target_place: str = ""
    target_xy: Optional[tuple[float, float]] = None
    confidence: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_instruction": self.raw_instruction,
            "target_name": self.target_name,
            "target_type": self.target_type,
            "target_building": self.target_building,
            "target_floor": self.target_floor,
            "target_place": self.target_place,
            "target_xy": list(self.target_xy) if self.target_xy else None,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroundedGoal":
        xy = data.get("target_xy")
        return cls(
            raw_instruction=data.get("raw_instruction", ""),
            target_name=data.get("target_name", ""),
            target_type=data.get("target_type", ""),
            target_building=data.get("target_building", ""),
            target_floor=data.get("target_floor", ""),
            target_place=data.get("target_place", ""),
            target_xy=tuple(xy) if xy else None,
            confidence=float(data.get("confidence", 0.0)),
            evidence=dict(data.get("evidence", {})),
        )


@dataclass
class SubTask:
    """A single executable subtask within a TaskPlan."""

    subtask_id: str
    workflow_phase: WorkflowPhase
    instruction: str
    target: GroundedGoal
    preferred_policy: str
    preconditions: List[str] = field(default_factory=list)
    completion_criteria: List[str] = field(default_factory=list)
    required_evidence: List[str] = field(default_factory=list)
    status: str = "pending"  # pending | active | completed | blocked | failed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subtask_id": self.subtask_id,
            "workflow_phase": self.workflow_phase.value,
            "instruction": self.instruction,
            "target": self.target.to_dict(),
            "preferred_policy": self.preferred_policy,
            "preconditions": self.preconditions,
            "completion_criteria": self.completion_criteria,
            "required_evidence": self.required_evidence,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubTask":
        return cls(
            subtask_id=data.get("subtask_id", ""),
            workflow_phase=WorkflowPhase(data.get("workflow_phase", "exit_nav")),
            instruction=data.get("instruction", ""),
            target=GroundedGoal.from_dict(data.get("target", {})),
            preferred_policy=data.get("preferred_policy", ""),
            preconditions=list(data.get("preconditions", [])),
            completion_criteria=list(data.get("completion_criteria", [])),
            required_evidence=list(data.get("required_evidence", [])),
            status=data.get("status", "pending"),
        )


@dataclass
class TaskPlan:
    """A decomposed plan of subtasks for a natural-language instruction."""

    task_id: str
    raw_instruction: str
    subtasks: List[SubTask]
    current_index: int = 0
    version: int = 1
    rationale: str = ""
    evidence: Optional[Dict[str, Any]] = field(default_factory=dict)

    def current_subtask(self) -> Optional[SubTask]:
        if 0 <= self.current_index < len(self.subtasks):
            return self.subtasks[self.current_index]
        return None

    def advance(self) -> Optional[SubTask]:
        """Move to the next pending subtask, returning it or None."""
        for idx in range(self.current_index + 1, len(self.subtasks)):
            if self.subtasks[idx].status == "pending":
                self.current_index = idx
                return self.subtasks[idx]
        return None

    def mark_status(self, subtask_id: str, status: str) -> bool:
        for subtask in self.subtasks:
            if subtask.subtask_id == subtask_id:
                subtask.status = status
                return True
        return False

    def completed_subtasks(self) -> List[SubTask]:
        return [s for s in self.subtasks if s.status == "completed"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "raw_instruction": self.raw_instruction,
            "subtasks": [s.to_dict() for s in self.subtasks],
            "current_index": self.current_index,
            "version": self.version,
            "rationale": self.rationale,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskPlan":
        return cls(
            task_id=data.get("task_id", ""),
            raw_instruction=data.get("raw_instruction", ""),
            subtasks=[SubTask.from_dict(s) for s in data.get("subtasks", [])],
            current_index=int(data.get("current_index", 0)),
            version=int(data.get("version", 1)),
            rationale=data.get("rationale", ""),
            evidence=dict(data.get("evidence", {})) if data.get("evidence") else {},
        )


@dataclass
class CognitiveToolCall:
    """A request from the executive agent to run a cognitive tool."""

    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"tool_name": self.tool_name, "arguments": self.arguments}


@dataclass
class CognitiveToolResult:
    """The result of executing a cognitive tool."""

    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    output: Any = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "output": _to_serializable(self.output),
            "error": self.error,
        }


@dataclass
class ExecutiveAction:
    """A structured high-level action from BrainAgent."""

    action: str = "continue_workflow"  # call_tool | create_plan | start_subtask | continue_workflow | verify | recover | replan | stop
    tool_name: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    selected_subtask_id: Optional[str] = None
    selected_workflow: Optional[WorkflowPhase] = None
    selected_skill: Optional[str] = None
    reason: str = ""
    prompt_summary: str = ""
    decision_json: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "selected_subtask_id": self.selected_subtask_id,
            "selected_workflow": self.selected_workflow.value if self.selected_workflow else None,
            "selected_skill": self.selected_skill,
            "reason": self.reason,
            "prompt_summary": self.prompt_summary,
            "decision_json": self.decision_json,
        }


@dataclass
class WorkflowStepResult:
    """Result of one workflow executor step (before simulator step)."""

    workflow_phase: WorkflowPhase
    subtask_id: str
    skill_request: Any = None
    skill_response: Any = None
    control_command: Optional[ControlCommand] = None
    progress: float = 0.0
    completion_candidate: bool = False
    failure_type: str = "none"
    recovery_hint: str = ""
    warnings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow_phase": self.workflow_phase.value,
            "subtask_id": self.subtask_id,
            "progress": self.progress,
            "completion_candidate": self.completion_candidate,
            "failure_type": self.failure_type,
            "recovery_hint": self.recovery_hint,
            "warnings": self.warnings,
        }


def _to_serializable(obj: Any) -> Any:
    """Best-effort serialization helper for tool outputs."""
    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, WorkflowPhase):
        return obj.value
    return obj


# ── Spatial types ──────────────────────────────────────────────────────────


@dataclass
class SpatialEntityCandidate:
    """A candidate spatial entity matched to a semantic target."""

    entity_id: str
    entity_type: str
    name: str = ""
    pose: Optional[Pose] = None
    region: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "unknown"
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "name": self.name,
            "pose": self.pose.to_dict() if self.pose else None,
            "region": self.region,
            "confidence": self.confidence,
            "source": self.source,
            "evidence": self.evidence,
        }


@dataclass
class GroundedSpatialEntities:
    """Semantic targets grounded to visual/map entity candidates."""

    raw_instruction: str = ""
    candidates: List[SpatialEntityCandidate] = field(default_factory=list)
    selected_entity_id: Optional[str] = None
    confidence: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_instruction": self.raw_instruction,
            "candidates": [c.to_dict() for c in self.candidates],
            "selected_entity_id": self.selected_entity_id,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }


@dataclass
class EntityMatchResult:
    """Result of matching a specific entity type against candidates."""

    entity_id: Optional[str]
    entity_type: str
    confidence: float
    source: str
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "confidence": self.confidence,
            "source": self.source,
            "reason": self.reason,
            "evidence": self.evidence,
        }


@dataclass
class SpatialMemoryEntry:
    """A remembered spatial entity with topology and visitation state."""

    entity_id: str
    entity_type: str
    name: str = ""
    building: str = "unknown"
    floor: str = "unknown"
    pose: Optional[Pose] = None
    region: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    visited_count: int = 0
    invalid: bool = False
    invalid_reason: str = ""
    source: str = "unknown"
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "name": self.name,
            "building": self.building,
            "floor": self.floor,
            "pose": self.pose.to_dict() if self.pose else None,
            "region": self.region,
            "confidence": self.confidence,
            "visited_count": self.visited_count,
            "invalid": self.invalid,
            "invalid_reason": self.invalid_reason,
            "source": self.source,
            "evidence": self.evidence,
        }
