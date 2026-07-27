"""Integration test for the brain-first I2O2IAgent loop."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from i2o2i_nav.agent.i2o2i_agent import I2O2IAgent
from i2o2i_nav.common.types import WorkflowPhase


def _make_floor_transition_task_config() -> dict:
    return {
        "episode_id": "brain_loop_floor_transition",
        "instruction": "去最近的星巴克",
        "scene_id": "mock_floor_transition",
        "start_pose": {"x": 2.0, "y": 8.0, "yaw": -1.5708},
        "source_building": "source_building",
        "target_building": "target_building",
        "route": [[6.5, 2.5], [10.0, 2.5], [14.5, 2.5]],
        "sim": {
            "backend": "mock",
            "scenes": {
                "mock_floor_transition": {
                    "name": "mock_floor_transition",
                    "start_pose": {"x": 2.0, "y": 8.0, "yaw": -1.5708},
                    "bounds": {"x_min": -1, "x_max": 21, "y_min": 3, "y_max": 11},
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
                        {
                            "name": "outdoor_path",
                            "points": [[5, 0], [20, 0], [20, 10], [5, 10]],
                            "domain": "outdoor",
                            "building": "unknown",
                            "floor": "outdoor",
                            "place": "sidewalk",
                            "color": [100, 160, 100],
                        },
                    ],
                    "goals": {"stairwell": (2.5, 5.5)},
                }
            },
        },
        "controller": {"linear_speed": 0.5, "angular_speed": 0.5},
        "workflows": {
            "floor_transition": {"instruction": "Go downstairs to the first floor."},
            "exit_nav": {"instruction": "Find the exit and leave the building.", "target_xy": [6.5, 2.5]},
            "outdoor_route": {"instruction": "Follow the outdoor route to the target building."},
        },
        "coordinator": {
            "policy_router": {
                "workflow_plan": ["floor_transition", "exit_nav", "outdoor_route"],
                "floor_transition_skill": "mock",
                "exit_nav_skill": "mock",
                "outdoor_route_skill": "mock",
            }
        },
        "scene_metadata": {
            "source_building": "source_building",
            "target_building": "target_building",
            "exit_floor": "1F",
            "buildings": ["target_building"],
            "pois": [
                {"name": "星巴克", "type": "poi", "building": "target_building", "floor": "1F", "xy": [18.0, 2.5]},
            ],
        },
    }


def test_brain_loop_trace_events(tmp_path: Path):
    task_config = _make_floor_transition_task_config()
    out_dir = tmp_path / "brain_loop"
    agent = I2O2IAgent(task_config, out_dir)
    summary = agent.run(max_steps=30)
    agent.close()

    trace_lines = (out_dir / "trace.jsonl").read_text(encoding="utf-8").strip().split("\n")
    events = [json.loads(line) for line in trace_lines]
    event_types = [e["event_type"] for e in events]

    assert "task_received" in event_types
    assert "task_plan_created" in event_types
    assert "subtask_started" in event_types
    assert "agent_decision" in event_types

    plan_events = [e for e in events if e["event_type"] == "task_plan_created"]
    assert len(plan_events) >= 1
    subtasks = plan_events[0]["data"]["subtasks"]
    assert subtasks[0]["workflow_phase"] == "floor_transition"

    started = [e for e in events if e["event_type"] == "subtask_started"]
    assert len(started) >= 1
    assert started[0]["data"]["workflow_phase"] == "floor_transition"


def test_brain_loop_first_subtask_from_location():
    task_config = _make_floor_transition_task_config()
    out_dir = Path("out/tests/brain_loop")
    out_dir.mkdir(parents=True, exist_ok=True)
    agent = I2O2IAgent(task_config, out_dir)
    # Force plan creation without running the full episode.
    from i2o2i_nav.common.types import LocationState, DomainState, BuildingState
    from i2o2i_nav.sim.mock import MockSimulator

    sim = MockSimulator(task_config["sim"])
    obs = sim.reset({"scene_id": "mock_floor_transition", "start_pose": task_config["start_pose"]})
    loc = agent.location_estimator.estimate(obs, sim.query_region())
    goal = agent.task_decomposer.resolve_goal(task_config["instruction"], loc)
    plan = agent.task_decomposer.decompose(task_config["instruction"], loc, goal)
    sim.close()
    agent.close()

    assert plan.subtasks[0].workflow_phase == WorkflowPhase.FLOOR_TRANSITION
    assert any(s.workflow_phase == WorkflowPhase.EXIT_NAV for s in plan.subtasks)
    assert any(s.workflow_phase == WorkflowPhase.OUTDOOR_ROUTE for s in plan.subtasks)
