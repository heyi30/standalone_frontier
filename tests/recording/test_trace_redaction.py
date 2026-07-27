"""Tests that sensitive or heavy data is not written to trace.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from i2o2i_nav.common.planning_types import GroundedGoal, TaskPlan
from i2o2i_nav.common.types import LocationState
from i2o2i_nav.recording.event_recorder import EventRecorder


def _load_trace_lines(tmp_path: Path) -> list:
    trace_path = tmp_path / "trace.jsonl"
    return [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_task_decomposition_redacts_image_base64(tmp_path: Path):
    recorder = EventRecorder(tmp_path, "episode_1")
    plan = TaskPlan(task_id="t1", raw_instruction="test", subtasks=[])
    llm_response = 'Here is a JSON {"key": "value"} and an image data:image/jpeg;base64,AAAAAAA='
    recorder.log_task_decomposition(
        llm_request={"text": "prompt", "image": "data:image/png;base64,BBBBBBB="},
        llm_response=llm_response,
        validation_result="accepted",
        final_plan=plan,
        grounded_goal=GroundedGoal(raw_instruction="test"),
    )
    recorder.close()

    lines = _load_trace_lines(tmp_path)
    event = lines[0]
    assert event["event_type"] == "task_decomposition"
    data_str = json.dumps(event["data"])
    assert "data:image/jpeg;base64" not in data_str
    assert "data:image/png;base64" not in data_str
    assert "<image-redacted>" in data_str


def test_location_estimate_logged(tmp_path: Path):
    recorder = EventRecorder(tmp_path, "episode_2")
    rule_state = LocationState()
    llm_state = LocationState()
    final_state = LocationState()
    recorder.log_location_estimate(rule_state, llm_state, final_state, "hybrid")
    recorder.close()

    lines = _load_trace_lines(tmp_path)
    event = lines[0]
    assert event["event_type"] == "location_estimate"
    assert event["data"]["source"] == "hybrid"
    assert "rule_state" in event["data"]
    assert "llm_state" in event["data"]
