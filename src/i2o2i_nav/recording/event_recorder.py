"""Episode event recorder for trace.jsonl."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from i2o2i_nav.common.types import (
    ControlCommand,
    EpisodeSummary,
    LocationState,
    ManagerDecision,
    Observation,
    PolicyRequest,
    PolicyResponse,
    TransitionVerdict,
    WorkflowResult,
)
from i2o2i_nav.common.planning_types import (
    CognitiveToolCall,
    CognitiveToolResult,
    ExecutiveAction,
    GroundedGoal,
    SubTask,
    TaskPlan,
)
from i2o2i_nav.llm.image_utils import redact_image_base64


class EventRecorder:
    """Records structured events to a JSONL trace file."""

    def __init__(self, out_dir: Path, episode_id: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = episode_id
        self.trace_path = self.out_dir / "trace.jsonl"
        self.summary_path = self.out_dir / "summary.json"
        self.report_path = self.out_dir / "analysis_report.md"
        self._file = self.trace_path.open("w", encoding="utf-8")
        self._start_time = time.time()
        self._event_count = 0

    def log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        record = {
            "event_type": event_type,
            "episode_id": self.episode_id,
            "event_index": self._event_count,
            "timestamp": time.time() - self._start_time,
            "data": data,
        }
        self._file.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        self._file.flush()
        self._event_count += 1

    def log_task_received(self, instruction: str, task_id: str, task_spec: Dict[str, Any]) -> None:
        self.log_event("task_received", {"instruction": instruction, "task_id": task_id, "task_spec": task_spec})

    def log_cognitive_tool_call(self, call: CognitiveToolCall) -> None:
        self.log_event("cognitive_tool_call", call.to_dict())

    def log_cognitive_tool_result(self, result: CognitiveToolResult) -> None:
        self.log_event("cognitive_tool_result", result.to_dict())

    def log_task_plan_created(self, plan: TaskPlan) -> None:
        self.log_event("task_plan_created", plan.to_dict())

    def log_subtask_started(self, subtask: SubTask) -> None:
        self.log_event("subtask_started", subtask.to_dict())

    def log_subtask_completed(self, subtask: SubTask, verdict: TransitionVerdict) -> None:
        self.log_event(
            "subtask_completed",
            {"subtask": subtask.to_dict(), "verdict": verdict.to_dict()},
        )

    def log_subtask_blocked(self, subtask: SubTask, reason: str) -> None:
        self.log_event("subtask_blocked", {"subtask": subtask.to_dict(), "reason": reason})

    def log_replan_requested(self, reason: str) -> None:
        self.log_event("replan_requested", {"reason": reason})

    def log_step_start(self, step: int, observation: Observation) -> None:
        # Do not write full RGB arrays into the trace; frames are already saved
        # to disk by FrameRecorder. Keeping pixel data in trace.jsonl makes it
        # grow by ~10 MB per step and hurts I/O performance.
        metadata = dict(observation.metadata or {})
        metadata.pop("rgb_views", None)
        self.log_event(
            "step_start",
            {
                "step": step,
                "pose": asdict(observation.pose),
                "step_timestamp": observation.timestamp,
                "metadata": metadata,
            },
        )

    def log_skill_request(self, request: PolicyRequest) -> None:
        data: Dict[str, Any] = {
            "instruction": request.instruction,
            "target_xy": request.target_xy,
            "target_building": request.target_building,
            "target_poi": request.target_poi,
            "memory_summary": request.memory_summary,
            "metadata": request.metadata,
        }
        if request.observation:
            data["pose"] = asdict(request.observation.pose)
            data["step"] = request.observation.step
        if request.location_state:
            data["location_state"] = request.location_state.to_dict()
        self.log_event("skill_request", data)

    def log_skill_response(self, response: PolicyResponse) -> None:
        self.log_event(
            "skill_response",
            {
                "action_commands": response.action_commands,
                "action_magnitudes": response.action_magnitudes,
                "waypoint_plan": [asdict(p) for p in response.waypoint_plan],
                "stop": response.stop,
                "arrive_pred": response.arrive_pred,
                "confidence": response.confidence,
                "reason": response.reason,
                "latency_sec": response.latency_sec,
                "service_error": response.service_error,
                "metadata": response.metadata,
            },
        )

    def log_controller_action(self, command: ControlCommand) -> None:
        self.log_event(
            "controller_action",
            {
                "mode": command.mode.value,
                "v": command.v,
                "w": command.w,
                "target_pose": asdict(command.target_pose) if command.target_pose else None,
                "stop": command.stop,
            },
        )

    def log_location_state(self, state: LocationState) -> None:
        self.log_event("location_state", state.to_dict())

    def log_location_estimate(
        self,
        rule_state: LocationState,
        llm_state: Optional[LocationState],
        final_state: LocationState,
        source: str,
    ) -> None:
        """Log a location-estimate decision, including rule/llm/fusion details."""
        data: Dict[str, Any] = {
            "source": source,
            "final_state": final_state.to_dict(),
            "rule_state": rule_state.to_dict(),
        }
        if llm_state is not None:
            data["llm_state"] = llm_state.to_dict()
        self.log_event("location_estimate", data)

    def log_task_decomposition(
        self,
        llm_request: Optional[Dict[str, Any]],
        llm_response: Optional[str],
        validation_result: str,
        final_plan: TaskPlan,
        grounded_goal: GroundedGoal,
    ) -> None:
        """Log a task-decomposition decision with redacted LLM payloads."""
        data: Dict[str, Any] = {
            "validation_result": validation_result,
            "final_plan": final_plan.to_dict(),
            "grounded_goal": grounded_goal.to_dict(),
        }
        if llm_request is not None:
            data["llm_request"] = redact_image_base64(str(llm_request))
        if llm_response is not None:
            data["llm_response_preview"] = redact_image_base64(llm_response)[:1000]
        self.log_event("task_decomposition", data)

    def log_transition_verdict(self, verdict: TransitionVerdict) -> None:
        self.log_event("transition_verdict", verdict.to_dict())

    def log_agent_decision(self, decision: ManagerDecision | ExecutiveAction) -> None:
        if isinstance(decision, ExecutiveAction):
            self.log_event("agent_decision", decision.to_dict())
        else:
            self.log_event(
                "agent_decision",
                {
                    "action": decision.action,
                    "selected_workflow": decision.selected_workflow.value if decision.selected_workflow else None,
                    "selected_skill": decision.selected_skill,
                    "reason": decision.reason,
                    "prompt_summary": decision.prompt_summary,
                    "decision_json": decision.decision_json,
                },
            )

    def log_memory_event(self, operation: str, key: str, value: Any) -> None:
        self.log_event("memory_event", {"operation": operation, "key": key, "value": value})

    def log_recovery_event(self, failure_type: str, hint: str, result: str) -> None:
        self.log_event("recovery_event", {"failure_type": failure_type, "hint": hint, "result": result})

    def log_progress_warning(self, warning_type: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.log_event(
            "progress_warning",
            {"warning_type": warning_type, "message": message, "metadata": metadata or {}},
        )

    def log_failure_injection(self, injection_type: str, details: Dict[str, Any]) -> None:
        self.log_event("failure_injection_event", {"injection_type": injection_type, "details": details})

    def log_workflow_event(self, workflow_name: str, event: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.log_event(
            "workflow_event",
            {"workflow_name": workflow_name, "event": event, "metadata": metadata or {}},
        )

    def write_summary(self, summary: EpisodeSummary) -> None:
        summary.trace_path = str(self.trace_path)
        summary.report_path = str(self.report_path)
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary.to_dict(), f, ensure_ascii=False, indent=2)

    def write_report(self, summary: EpisodeSummary, notes: Optional[str] = None) -> None:
        lines = [
            f"# Episode Analysis Report: {self.episode_id}",
            "",
            "## Summary",
            "",
            f"- Success: {summary.success}",
            f"- End-to-End Success: {summary.end_to_end_success}",
            f"- Exit Success: {summary.exit_success}",
            f"- Outdoor Arrival: {summary.outdoor_arrival}",
            f"- Entrance Success: {summary.entrance_success}",
            f"- Post-Entry Success: {summary.post_entry_success}",
            f"- False Transitions: {summary.false_transition_count}",
            f"- Wrong Entrances: {summary.wrong_entrance_count}",
            f"- Skill Calls: {summary.num_skill_calls}",
            f"- Total Skill Latency: {summary.total_skill_latency_sec:.3f}s",
            f"- Steps: {summary.num_steps}",
            f"- Failure Type: {summary.failure_type.value}",
            "",
            "## Trace",
            "",
            f"- `{self.trace_path}`",
            "",
        ]
        if notes:
            lines.extend(["## Notes", "", notes, ""])
        self.report_path.write_text("\n".join(lines), encoding="utf-8")

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


# ── Helpers ──────────────────────────────────────────────────────────────


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


import numpy as np
