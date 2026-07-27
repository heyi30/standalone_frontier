"""Tests for local trajectory lookup skill."""

from __future__ import annotations

import json

from i2o2i_nav.common.types import SkillRequest
from i2o2i_nav.skills.adapters.trajectory import TrajectorySkill
from i2o2i_nav.skills.registry import create_skill, list_skills


def _write_route(path, start="A", end="B") -> None:
    path.write_text(
        json.dumps(
            {
                "start": start,
                "end": end,
                "route": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                "origin_world": [1.0, 2.0, 0.1],
                "destination_world": [5.0, 6.0, 0.2],
            }
        ),
        encoding="utf-8",
    )


def test_trajectory_skill_returns_forward_route(tmp_path):
    _write_route(tmp_path / "route.json")
    skill = TrajectorySkill({"trajectory_dir": str(tmp_path)})

    response = skill.act(SkillRequest(metadata={"start": "A", "end": "B"}))

    assert response.ok
    assert response.raw_output["route"] == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert response.raw_output["origin_world"] == [1.0, 2.0, 0.1]
    assert response.raw_output["destination_world"] == [5.0, 6.0, 0.2]
    assert response.raw_output["reversed"] is False
    assert len(response.waypoint_plan) == 3


def test_trajectory_skill_reverses_existing_route(tmp_path):
    _write_route(tmp_path / "route.json")
    skill = TrajectorySkill({"trajectory_dir": str(tmp_path)})

    response = skill.lookup("B", "A")

    assert response.ok
    assert response.raw_output["route"] == [[5.0, 6.0], [3.0, 4.0], [1.0, 2.0]]
    assert response.raw_output["origin_world"] == [5.0, 6.0, 0.2]
    assert response.raw_output["destination_world"] == [1.0, 2.0, 0.1]
    assert response.raw_output["reversed"] is True


def test_trajectory_skill_uses_filename_names(tmp_path):
    path = tmp_path / "Lobby__Exit.json"
    path.write_text(
        json.dumps(
            {
                "route": [[0.0, 0.0], [1.0, 0.0]],
                "origin_world": [0.0, 0.0, 0.0],
                "destination_world": [1.0, 0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    skill = TrajectorySkill({"trajectory_dir": str(tmp_path)})

    response = skill.act(SkillRequest(metadata={"origin": "Lobby", "destination": "Exit"}))

    assert response.ok
    assert response.raw_output["trajectory_start"] == "Lobby"
    assert response.raw_output["trajectory_end"] == "Exit"


def test_trajectory_skill_unknown_pair_returns_name_error(tmp_path):
    _write_route(tmp_path / "route.json")
    skill = TrajectorySkill({"trajectory_dir": str(tmp_path)})

    response = skill.act(SkillRequest(metadata={"start": "A", "end": "C"}))

    assert not response.ok
    assert response.service_error == "name_error: unknown trajectory start='A' end='C'"


def test_trajectory_skill_registered(tmp_path):
    _write_route(tmp_path / "route.json")

    assert "trajectory" in list_skills()
    skill = create_skill("trajectory", {"trajectory_dir": str(tmp_path)})

    response = skill.act(SkillRequest(metadata={"start": "A", "end": "B"}))
    assert response.ok
