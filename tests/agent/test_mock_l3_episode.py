"""Integration test for mock L3 ExitNav -> OutdoorRoute workflow."""

from __future__ import annotations

from pathlib import Path

import yaml

from i2o2i_nav.agent.i2o2i_agent import I2O2IAgent


def test_mock_exitnav_outdoorroute():
    task_path = Path("configs/tasks/workflows/mock_exitnav_outdoorroute.yaml")
    task_config = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    agent = I2O2IAgent(task_config, Path("out/tests/mock_l3"))
    summary = agent.run(max_steps=100)
    agent.close()
    assert summary.success is True
    assert summary.end_to_end_success is True
    assert summary.exit_success is True
    assert summary.false_transition_count == 0
    assert summary.num_skill_calls > 0
