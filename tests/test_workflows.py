"""Standalone workflow tests."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from i2o2i_nav.common.types import DomainState, WorkflowPhase
from i2o2i_nav.control.local_controller import LocalController
from i2o2i_nav.coordinator.location_state.rule import RuleLocationStateEstimator
from i2o2i_nav.coordinator.memory import LongHorizonMemory
from i2o2i_nav.sim.mock import MockSimulator
from i2o2i_nav.skills.adapters.mock import MockSkill
from i2o2i_nav.workflows.exit_nav import ExitNavWorkflow
from i2o2i_nav.workflows.outdoor_route import OutdoorRouteWorkflow


def _load_task_config() -> dict:
    task_path = Path("configs/tasks/workflows/mock_exitnav_outdoorroute.yaml")
    return yaml.safe_load(task_path.read_text(encoding="utf-8"))


def test_exitnav_workflow():
    """ExitNav workflow should drive the agent from indoor source building to outdoor."""
    task_config = _load_task_config()
    sim_config = task_config.get("sim", {})
    sim = MockSimulator(sim_config)
    obs = sim.reset(
        {
            "scene_id": "mock_l3_default",
            "start_pose": {"x": 2.0, "y": 2.0, "yaw": 0.0},
        }
    )

    skill = MockSkill({"name": "mock", "mode": "discrete", "stop_distance": 0.3})
    workflow = ExitNavWorkflow(
        {"instruction": "Find the exit and leave the building.", "target_xy": [6.5, 2.5]},
        skill,
    )
    estimator = RuleLocationStateEstimator(task_config.get("coordinator", {}).get("location_state", {}))
    memory = LongHorizonMemory()
    controller = LocalController(task_config.get("controller", {}))

    completed = False
    location_state = None
    for step in range(100):
        region = sim.query_region()
        location_state = estimator.estimate(obs, region, WorkflowPhase.EXIT_NAV)

        result = workflow.run_step(obs, location_state, memory)
        assert result.skill_response is not None
        assert result.skill_response.service_error is None, f"service error: {result.skill_response.service_error}"

        command = controller.update(result.skill_response)
        obs = sim.step(command)

        if workflow.is_completed(result, location_state):
            completed = True
            break

        # If not yet completed, the workflow must still be enterable.
        assert workflow.can_enter(location_state, memory), "exit_nav should be enterable"

    sim.close()
    assert completed, "ExitNav workflow did not complete"
    assert location_state is not None
    assert location_state.domain_state == DomainState.OUTDOOR
    assert sim.get_pose().x > 6.0, "agent should have left the building"


def test_outdoor_route_workflow():
    """OutdoorRoute workflow should follow a sequence of outdoor waypoints to target building."""
    task_config = _load_task_config()
    sim_config = task_config.get("sim", {})
    sim = MockSimulator(sim_config)
    # Start just outside the source building
    obs = sim.reset(
        {
            "scene_id": "mock_l3_default",
            "start_pose": {"x": 6.5, "y": 2.5, "yaw": 0.0},
        }
    )

    route = task_config.get("route", [])
    assert len(route) >= 1
    skill = MockSkill({"name": "mock", "mode": "waypoint", "stop_distance": 0.3})
    workflow = OutdoorRouteWorkflow(
        {
            "instruction": "Follow the outdoor route to the target building.",
            "route": route,
            "target_building": task_config.get("target_building", "target_building"),
            "approach_distance": 0.5,
        },
        skill,
    )
    estimator = RuleLocationStateEstimator(task_config.get("coordinator", {}).get("location_state", {}))
    memory = LongHorizonMemory()
    controller = LocalController(task_config.get("controller", {}))

    completed = False
    for step in range(200):
        region = sim.query_region()
        location_state = estimator.estimate(obs, region, WorkflowPhase.OUTDOOR_ROUTE)
        assert workflow.can_enter(location_state, memory), "outdoor_route should be enterable"

        result = workflow.run_step(obs, location_state, memory)
        assert result.skill_response is not None
        assert result.skill_response.service_error is None, f"service error: {result.skill_response.service_error}"

        command = controller.update(result.skill_response)
        obs = sim.step(command)

        if workflow.is_completed(result, location_state):
            completed = True
            break

    sim.close()
    assert completed, "OutdoorRoute workflow did not complete"
    final_pose = sim.get_pose()
    target = route[-1]
    dist = math.hypot(final_pose.x - target[0], final_pose.y - target[1])
    assert dist < 1.0, f"agent ended far from target: {dist:.2f}m"
