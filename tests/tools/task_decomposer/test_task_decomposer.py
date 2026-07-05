"""Tests for task decomposers (rule, LLM, hybrid)."""

from __future__ import annotations

from typing import Any, Dict, List

from i2o2i_nav.common.planning_types import GroundedGoal
from i2o2i_nav.common.types import BuildingState, DomainState, LocationState, WorkflowPhase
from i2o2i_nav.tools.task_decomposer import (
    TaskDecomposerProtocol,
    create_task_decomposer,
)
from i2o2i_nav.tools.task_decomposer.hybrid import HybridTaskDecomposer
from i2o2i_nav.tools.task_decomposer.llm import LLMTaskDecomposer
from i2o2i_nav.tools.task_decomposer.rule import RuleTaskDecomposer
from i2o2i_nav.llm.base import BaseLLMClient


class FakeLLMClient(BaseLLMClient):
    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.calls: List[List[Dict[str, Any]]] = []

    def is_available(self) -> bool:
        return True

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> str:
        self.calls.append(messages)
        if not self.responses:
            raise RuntimeError("no more fake responses")
        return self.responses.pop(0)


def _scene_metadata() -> Dict[str, Any]:
    return {
        "source_building": "source_building",
        "target_building": "target_building",
        "exit_floor": "1F",
        "buildings": ["target_building"],
        "pois": [
            {"name": "星巴克", "type": "poi", "building": "target_building", "floor": "1F", "xy": [18.0, 2.5]},
        ],
    }


def _decomposer() -> RuleTaskDecomposer:
    return RuleTaskDecomposer({"scene_metadata": _scene_metadata()})


def test_rule_second_floor_plan_includes_floor_transition():
    dec = _decomposer()
    loc = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, floor_state="2F")
    goal = GroundedGoal(target_name="星巴克", target_building="target_building", target_type="poi")
    plan = dec.decompose("去最近的星巴克", loc, goal)
    phases = [s.workflow_phase for s in plan.subtasks]
    assert phases[0] == WorkflowPhase.FLOOR_TRANSITION
    assert WorkflowPhase.EXIT_NAV in phases
    assert WorkflowPhase.OUTDOOR_ROUTE in phases


def test_rule_first_floor_plan_starts_with_exit_nav():
    dec = _decomposer()
    loc = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, floor_state="1F")
    goal = GroundedGoal(target_name="星巴克", target_building="target_building", target_type="poi")
    plan = dec.decompose("去最近的星巴克", loc, goal)
    phases = [s.workflow_phase for s in plan.subtasks]
    assert phases[0] == WorkflowPhase.EXIT_NAV
    assert WorkflowPhase.FLOOR_TRANSITION not in phases


def test_rule_outdoor_plan_starts_with_outdoor_route():
    dec = _decomposer()
    loc = LocationState(domain_state=DomainState.OUTDOOR, floor_state="outdoor")
    goal = GroundedGoal(target_name="星巴克", target_building="target_building", target_type="poi")
    plan = dec.decompose("去最近的星巴克", loc, goal)
    phases = [s.workflow_phase for s in plan.subtasks]
    assert phases[0] == WorkflowPhase.OUTDOOR_ROUTE
    assert WorkflowPhase.EXIT_NAV not in phases


def test_rule_ungrounded_goal_marks_blocked():
    dec = RuleTaskDecomposer({"scene_metadata": {}})
    loc = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, floor_state="1F")
    goal = dec.resolve_goal("去一个不知道在哪的地方", loc)
    assert goal.target_type == "unknown"
    assert goal.confidence == 0.0
    plan = dec.decompose("去一个不知道在哪的地方", loc, goal)
    assert plan.subtasks[0].status == "blocked"


def test_rule_resolve_goal_from_poi():
    dec = _decomposer()
    loc = LocationState(domain_state=DomainState.INDOOR, floor_state="2F")
    goal = dec.resolve_goal("去最近的星巴克", loc)
    assert goal.target_name == "星巴克"
    assert goal.target_building == "target_building"
    assert goal.confidence > 0


def test_rule_class_is_protocol():
    dec = RuleTaskDecomposer({"scene_metadata": _scene_metadata()})
    assert isinstance(dec, TaskDecomposerProtocol)


def test_factory_rule_backend():
    dec = create_task_decomposer({"backend": "rule"})
    assert isinstance(dec, RuleTaskDecomposer)


def test_factory_llm_backend():
    dec = create_task_decomposer({"backend": "llm"})
    assert isinstance(dec, LLMTaskDecomposer)


def test_factory_hybrid_backend():
    dec = create_task_decomposer({"backend": "hybrid"})
    assert isinstance(dec, HybridTaskDecomposer)


def test_llm_resolve_goal_valid_json():
    response = (
        '{"goal": {"target_type": "poi", "target": "星巴克", "target_xy": [18.0, 2.5], '
        '"confidence": 0.9, "rationale": "matched POI"}, '
        '"subtasks": [{"workflow_phase": "floor_transition", "target_type": "floor", '
        '"target": "1F", "target_xy": null, "preferred_policy": "uninavid", '
        '"instruction": "go to 1F", "confidence": 0.9, "rationale": "need exit floor"}]}'
    )
    fake = FakeLLMClient([response])
    dec = LLMTaskDecomposer({"llm": {}})
    dec.client = fake
    loc = LocationState(domain_state=DomainState.INDOOR, floor_state="2F")
    goal = dec.resolve_goal("去最近的星巴克", loc)
    assert goal.target_name == "星巴克"
    assert goal.target_type == "poi"
    assert goal.confidence == 0.9


def test_llm_decompose_valid_json():
    response = '{"subtasks": [{"workflow_phase": "floor_transition", "target_type": "floor", "target": "1F", "target_xy": null, "preferred_policy": "uninavid", "instruction": "go to 1F", "confidence": 0.9, "rationale": "need exit floor"}]}'
    fake = FakeLLMClient([response])
    dec = LLMTaskDecomposer({"llm": {}})
    dec.client = fake
    loc = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, floor_state="2F")
    goal = GroundedGoal(target_name="星巴克", target_building="target_building", target_type="poi")
    plan = dec.decompose("去星巴克", loc, goal)
    assert plan.subtasks[0].workflow_phase == WorkflowPhase.FLOOR_TRANSITION


def test_llm_invalid_json_falls_back_to_rule():
    fake = FakeLLMClient(["not json"])
    dec = LLMTaskDecomposer({"llm": {}})
    dec.client = fake
    loc = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, floor_state="1F")
    goal = GroundedGoal(target_name="星巴克", target_building="target_building", target_type="poi")
    plan = dec.decompose("去星巴克", loc, goal)
    phases = [s.workflow_phase for s in plan.subtasks]
    assert WorkflowPhase.EXIT_NAV in phases
    assert "fallback" in plan.rationale.lower()


def test_hybrid_uses_llm_then_falls_back():
    fake = FakeLLMClient(["not json"])
    dec = HybridTaskDecomposer({"llm": {}, "scene_metadata": _scene_metadata()})
    dec.llm.client = fake
    loc = LocationState(domain_state=DomainState.INDOOR, building_state=BuildingState.SOURCE_BUILDING, floor_state="1F")
    goal = GroundedGoal(target_name="星巴克", target_building="target_building", target_type="poi")
    plan = dec.decompose("去星巴克", loc, goal)
    phases = [s.workflow_phase for s in plan.subtasks]
    assert WorkflowPhase.EXIT_NAV in phases
    assert plan.evidence.get("source") == "llm_fallback_rule"
