"""Tests for BrainAgent (without real API calls)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np

from i2o2i_nav.agent.brain_agent import BrainAgent
from i2o2i_nav.common.planning_types import ExecutiveAction, GroundedGoal, SubTask, TaskPlan
from i2o2i_nav.common.types import LocationState, Observation, Pose, WorkflowPhase
from i2o2i_nav.coordinator.memory import LongHorizonMemory


class FakeLLMClient:
    """A deterministic fake LLM client for testing."""

    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.idx = 0
        self.available = True

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7, json_mode: bool = False) -> str:
        if self.idx >= len(self.responses):
            return "{}"
        resp = self.responses[self.idx]
        self.idx += 1
        return resp

    def is_available(self) -> bool:
        return self.available


def test_unconfigured_fallback():
    agent = BrainAgent({
        "model": "test",
        "api_key_env": "UNSET_KIMI_KEY_TEST",
        "base_url": "http://localhost:9999",
    })
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(0, 0, 0), step=0)
    action = agent.start_task("go to starbucks", obs, LongHorizonMemory())
    assert action.action == "call_tool"
    assert action.tool_name == "estimate_location"


def test_parse_action_json():
    agent = BrainAgent({})
    raw = json.dumps({
        "action": "start_subtask",
        "selected_subtask_id": "subtask_001",
        "selected_workflow": "outdoor_route",
        "selected_skill": "socialnav",
        "reason": "exit done",
    })
    action = agent._parse_action(raw, current_workflow=WorkflowPhase.EXIT_NAV)
    assert action.action == "start_subtask"
    assert action.selected_subtask_id == "subtask_001"
    assert action.selected_workflow == WorkflowPhase.OUTDOOR_ROUTE
    assert action.selected_skill == "socialnav"


def test_disallowed_workflow_rejected():
    agent = BrainAgent({"allowed_workflows": ["exit_nav"]})
    raw = json.dumps({"action": "switch", "selected_workflow": "outdoor_route"})
    action = agent._parse_action(raw)
    assert action.selected_workflow is None


def test_first_action_requests_location():
    client = FakeLLMClient([json.dumps({
        "action": "call_tool",
        "tool_name": "estimate_location",
        "arguments": {"current_phase": "exit_nav"},
        "reason": "Need location first",
    })])
    agent = BrainAgent({}, client=client)
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(0, 0, 0), step=0)
    action = agent.start_task("去最近的星巴克", obs, LongHorizonMemory())
    assert action.action == "call_tool"
    assert action.tool_name == "estimate_location"


def test_decide_next_requests_decompose_after_location():
    client = FakeLLMClient([json.dumps({
        "action": "call_tool",
        "tool_name": "decompose_task",
        "arguments": {},
        "reason": "Have location, now decompose",
    })])
    agent = BrainAgent({}, client=client)
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(2, 2, 0), step=1)
    context = {
        "step": 1,
        "instruction": "去最近的星巴克",
        "observation": obs,
        "location_state": LocationState(domain_state="indoor", floor_state="2F"),
        "active_workflow": WorkflowPhase.EXIT_NAV,
        "progress_warnings": [],
        "completion_candidate": False,
    }
    action = agent.decide_next(context)
    assert action.action == "call_tool"
    assert action.tool_name == "decompose_task"


def test_decide_next_starts_subtask_after_plan():
    client = FakeLLMClient([json.dumps({
        "action": "start_subtask",
        "selected_subtask_id": "subtask_000_floor_transition",
        "selected_workflow": "floor_transition",
        "selected_skill": "uninavid",
        "reason": "Start first subtask",
    })])
    agent = BrainAgent({}, client=client)
    plan = TaskPlan(
        task_id="t1",
        raw_instruction="去最近的星巴克",
        subtasks=[SubTask(
            subtask_id="subtask_000_floor_transition",
            workflow_phase=WorkflowPhase.FLOOR_TRANSITION,
            instruction="go to 1F",
            target=GroundedGoal(target_name="1F"),
            preferred_skill="uninavid",
        )],
    )
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(0, 0, 0), step=2)
    context = {
        "step": 2,
        "instruction": "去最近的星巴克",
        "observation": obs,
        "location_state": LocationState(domain_state="indoor", floor_state="2F"),
        "task_plan": plan,
        "active_workflow": None,
        "progress_warnings": [],
        "completion_candidate": False,
    }
    action = agent.decide_next(context)
    assert action.action == "start_subtask"
    assert action.selected_subtask_id == "subtask_000_floor_transition"


def test_decide_next_verifies_before_switch():
    client = FakeLLMClient([json.dumps({
        "action": "verify",
        "reason": "Completion candidate, verify first",
    })])
    agent = BrainAgent({}, client=client)
    obs = Observation(rgb_front=np.zeros((10, 10, 3), dtype=np.uint8), pose=Pose(0, 0, 0), step=5)
    context = {
        "step": 5,
        "instruction": "go to starbucks",
        "observation": obs,
        "location_state": LocationState(domain_state="outdoor"),
        "active_workflow": WorkflowPhase.EXIT_NAV,
        "progress_warnings": [],
        "completion_candidate": True,
    }
    action = agent.decide_next(context)
    assert action.action == "verify"


def test_kimi_cannot_emit_control_command():
    agent = BrainAgent({})
    raw = json.dumps({
        "action": "call_tool",
        "tool_name": "recover",
        "arguments": {"command": {"v": 0.5, "w": 0.0}},
        "reason": "trying to emit command",
    })
    action = agent._parse_action(raw)
    # A tool call is allowed, but it is not a direct ControlCommand schema.
    assert action.action == "call_tool"
    assert action.tool_name == "recover"


