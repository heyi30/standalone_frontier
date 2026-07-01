"""Tests for CognitiveToolRegistry."""

from __future__ import annotations

import numpy as np
import pytest

from i2o2i_nav.common.planning_types import CognitiveToolCall, GroundedGoal
from i2o2i_nav.common.types import DomainState, LocationState, Observation, Pose, SkillResponse, WorkflowPhase
from i2o2i_nav.coordinator.cognitive_tools import CognitiveToolRegistry
from i2o2i_nav.coordinator.location_state import create_location_state_estimator
from i2o2i_nav.coordinator.location_state.rule import RuleLocationStateEstimator
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.coordinator.progress_monitor import ProgressMonitor
from i2o2i_nav.coordinator.recovery import RecoveryManager
from i2o2i_nav.coordinator.task_decomposer import create_task_decomposer
from i2o2i_nav.coordinator.task_decomposer.rule import RuleTaskDecomposer
from i2o2i_nav.coordinator.transition_verifier import TransitionVerifier


def _make_registry(scene_metadata=None) -> CognitiveToolRegistry:
    memory = LongHorizonMemory()
    return CognitiveToolRegistry(
        location_estimator=RuleLocationStateEstimator({}),
        transition_verifier=TransitionVerifier({}),
        progress_monitor=ProgressMonitor({}),
        recovery_manager=RecoveryManager({}),
        memory=memory,
        task_decomposer=RuleTaskDecomposer({"scene_metadata": scene_metadata or {}}),
    )


def test_list_tools():
    registry = _make_registry()
    tools = registry.list_tools()
    assert "estimate_location" in tools
    assert "decompose_task" in tools
    assert "verify_transition" in tools


def test_unknown_tool_rejected():
    registry = _make_registry()
    result = registry.call(CognitiveToolCall(tool_name="fake_tool", arguments={}))
    assert not result.ok
    assert "Unknown cognitive tool" in result.error


def test_estimate_location():
    registry = _make_registry()
    obs = {
        "pose": {"x": 1.0, "y": 2.0, "yaw": 0.0},
        "step": 0,
        "metadata": {"region": {"domain": "indoor", "building": "source_building", "floor": "2F"}},
    }
    result = registry.call(CognitiveToolCall(tool_name="estimate_location", arguments={
        "observation": obs,
        "current_phase": "exit_nav",
    }))
    assert result.ok, result.error
    state = result.output
    assert isinstance(state, LocationState)
    assert state.domain_state == DomainState.INDOOR


def test_ground_goal_and_decompose_from_poi():
    scene = {
        "pois": [
            {"name": "星巴克", "type": "poi", "building": "target_building", "floor": "1F", "xy": [18.0, 2.5]},
        ],
        "buildings": ["target_building"],
    }
    registry = _make_registry(scene)
    ground_result = registry.call(CognitiveToolCall(tool_name="ground_goal", arguments={
        "instruction": "去最近的星巴克",
        "location_state": LocationState(domain_state=DomainState.INDOOR, floor_state="2F").to_dict(),
        "map_context": scene,
    }))
    assert ground_result.ok, ground_result.error
    goal = ground_result.output
    assert isinstance(goal, GroundedGoal)
    assert "星巴克" in goal.target_name

    decompose_result = registry.call(CognitiveToolCall(tool_name="decompose_task", arguments={
        "instruction": "去最近的星巴克",
        "location_state": LocationState(domain_state=DomainState.INDOOR, floor_state="2F").to_dict(),
        "grounded_goal": goal.to_dict(),
    }))
    assert decompose_result.ok, decompose_result.error
    plan = decompose_result.output
    phases = [s.workflow_phase for s in plan.subtasks]
    assert WorkflowPhase.FLOOR_TRANSITION in phases
    assert WorkflowPhase.EXIT_NAV in phases
    assert WorkflowPhase.OUTDOOR_ROUTE in phases


def test_decompose_no_floor_transition_when_on_exit_floor():
    scene = {"pois": [{"name": "星巴克", "type": "poi", "building": "target_building", "floor": "1F", "xy": [18.0, 2.5]}]}
    registry = _make_registry(scene)
    goal = registry.task_decomposer.resolve_goal("去星巴克", LocationState(domain_state=DomainState.INDOOR, floor_state="1F"), scene)
    plan = registry.task_decomposer.decompose("去星巴克", LocationState(domain_state=DomainState.INDOOR, floor_state="1F"), goal)
    phases = [s.workflow_phase for s in plan.subtasks]
    assert WorkflowPhase.FLOOR_TRANSITION not in phases
    assert phases[0] == WorkflowPhase.EXIT_NAV


def test_verify_transition_floor_gate():
    registry = _make_registry()
    current_subtask = {
        "subtask_id": "subtask_000_floor_transition",
        "workflow_phase": "floor_transition",
        "target": {"target_floor": "1F"},
    }
    next_subtask = {
        "subtask_id": "subtask_001_exit_nav",
        "workflow_phase": "exit_nav",
    }
    result = registry.call(CognitiveToolCall(tool_name="verify_transition", arguments={
        "current_subtask": current_subtask,
        "next_subtask": next_subtask,
        "location_state": LocationState(domain_state=DomainState.INDOOR, floor_state="2F").to_dict(),
    }))
    assert result.ok, result.error
    completion = result.output["completion_verdict"]
    assert completion.current_completed is False


def test_recover_tool():
    registry = _make_registry()
    result = registry.call(CognitiveToolCall(tool_name="recover", arguments={
        "failure_type": "skill_stuck",
        "location_state": LocationState().to_dict(),
    }))
    assert result.ok, result.error
    assert "hint" in result.output


def test_verify_transition_preserves_action_magnitudes():
    registry = _make_registry()
    response = SkillResponse(
        action_commands=["forward", "left"],
        action_magnitudes=[0.5, 0.3],
        stop=False,
    )
    current_subtask = {
        "subtask_id": "subtask_000_exit_nav",
        "workflow_phase": "exit_nav",
    }
    result = registry.call(CognitiveToolCall(tool_name="verify_transition", arguments={
        "current_subtask": current_subtask,
        "skill_response": response.to_dict(),
    }))
    assert result.ok, result.error
    assert result.output["completion_verdict"] is not None
    assert result.output["switch_verdict"] is not None


def test_deserialize_skill_response_keeps_action_magnitudes():
    data = {
        "action_commands": ["forward", "left"],
        "action_magnitudes": [0.5, 0.3],
        "waypoint_plan": [],
        "stop": False,
    }
    response = CognitiveToolRegistry._deserialize_skill_response(data)
    assert response.action_commands == ["forward", "left"]
    assert response.action_magnitudes == pytest.approx([0.5, 0.3])


def test_factory_created_estimator_and_decomposer_in_registry():
    """CognitiveToolRegistry accepts factory-created protocol instances."""
    from i2o2i_nav.coordinator.location_state import LocationStateEstimatorProtocol
    from i2o2i_nav.coordinator.task_decomposer import TaskDecomposerProtocol

    location_estimator = create_location_state_estimator({"backend": "rule"})
    task_decomposer = create_task_decomposer({"backend": "rule", "scene_metadata": {}})
    assert isinstance(location_estimator, LocationStateEstimatorProtocol)
    assert isinstance(task_decomposer, TaskDecomposerProtocol)

    registry = CognitiveToolRegistry(
        location_estimator=location_estimator,
        transition_verifier=TransitionVerifier({}),
        progress_monitor=ProgressMonitor({}),
        recovery_manager=RecoveryManager({}),
        memory=LongHorizonMemory(),
        task_decomposer=task_decomposer,
    )
    result = registry.call(CognitiveToolCall(tool_name="estimate_location", arguments={
        "observation": {
            "pose": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            "step": 0,
            "metadata": {"region": {"domain": "outdoor", "floor": "outdoor"}},
        },
        "current_phase": "outdoor_route",
    }))
    assert result.ok, result.error
    assert result.output.domain_state == DomainState.OUTDOOR
