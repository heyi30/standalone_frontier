"""Tests for FloorTransitionWorkflow and floor-aware transition verifier."""

from __future__ import annotations

from pathlib import Path

import yaml

from i2o2i_nav.common.types import DomainState, WorkflowPhase, WorkflowResult
from i2o2i_nav.control.local_controller import LocalController
from i2o2i_nav.coordinator.location_state.rule import RuleLocationStateEstimator
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.coordinator.transition_verifier import TransitionVerifier
from i2o2i_nav.sim.mock import MockSimulator
from i2o2i_nav.skills.adapters.mock import MockSkill
from i2o2i_nav.workflows.floor_transition import FloorTransitionWorkflow


def _floor_transition_scene() -> dict:
    return {
        "name": "mock_floor_transition",
        "start_pose": {"x": 2.0, "y": 8.0, "yaw": -1.5708},
        "bounds": {"x_min": -1, "x_max": 8, "y_min": 3, "y_max": 11},
        "regions": [
            {
                "name": "source_2f",
                "points": [[0, 5], [5, 5], [5, 10], [0, 10]],
                "domain": "indoor",
                "building": "source_building",
                "floor": "2F",
                "place": "corridor",
                "color": [200, 200, 220],
            },
            {
                "name": "stairwell",
                "points": [[2, 4], [3, 4], [3, 6], [2, 6]],
                "domain": "transition",
                "building": "source_building",
                "floor": "1F",
                "place": "stairwell",
                "color": [180, 180, 100],
            },
            {
                "name": "source_1f",
                "points": [[0, 0], [5, 0], [5, 4], [0, 4]],
                "domain": "indoor",
                "building": "source_building",
                "floor": "1F",
                "place": "lobby",
                "color": [200, 200, 220],
            },
        ],
        "goals": {"stairwell": (2.5, 5.5)},
    }


def test_floor_transition_workflow():
    sim_config = {"backend": "mock", "scenes": {"mock_floor_transition": _floor_transition_scene()}}
    sim = MockSimulator(sim_config)
    obs = sim.reset({"scene_id": "mock_floor_transition", "start_pose": {"x": 2.0, "y": 8.0, "yaw": -1.5708}})

    skill = MockSkill({"name": "mock", "mode": "discrete", "stop_distance": 0.3})
    workflow = FloorTransitionWorkflow(
        {"instruction": "Go downstairs to the first floor.", "target_floor": "1F", "target_xy": [2.5, 5.5]},
        skill,
    )
    estimator = RuleLocationStateEstimator({})
    memory = LongHorizonMemory()
    controller = LocalController({})

    completed = False
    location_state = None
    for step in range(100):
        region = sim.query_region()
        location_state = estimator.estimate(obs, region, WorkflowPhase.FLOOR_TRANSITION)

        if not workflow.can_enter(location_state, memory):
            # Should still be possible to finish if we are already at the target floor.
            if workflow.is_completed(WorkflowResult(workflow_name=workflow.name), location_state):
                completed = True
                break
            raise AssertionError("floor_transition became unenterable before completion")

        result = workflow.run_step(obs, location_state, memory)
        command = controller.update(result.skill_response)
        obs = sim.step(command)

        if workflow.is_completed(result, location_state):
            completed = True
            break

    sim.close()
    assert completed, "FloorTransition workflow did not complete"
    assert location_state is not None
    assert location_state.floor_state == "1F"


def test_verifier_blocks_exit_until_floor_reached():
    verifier = TransitionVerifier({})
    memory = LongHorizonMemory()

    state_2f = type("Loc", (), {})()
    state_2f.domain_state = DomainState.INDOOR
    state_2f.building_state = type("B", (), {"value": "source_building"})()
    state_2f.floor_state = "2F"
    state_2f.confidence = 0.8

    verdict = verifier.can_switch(
        WorkflowPhase.FLOOR_TRANSITION,
        WorkflowPhase.EXIT_NAV,
        state_2f,
        memory,
        context={"target_floor": "1F"},
    )
    assert verdict.can_switch is False
    assert "exit_floor_not_reached" in verdict.missing_evidence

    completion = verifier.is_subgoal_completed(
        WorkflowPhase.FLOOR_TRANSITION,
        None,
        state_2f,
        None,
        context={"target_floor": "1F"},
    )
    assert completion.current_completed is False
