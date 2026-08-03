import json

from i2o2i_nav.tools.generate_amap_like_route import load_reference_trajectory


def _write_reference(tmp_path):
    path = tmp_path / "references.json"
    path.write_text(
        json.dumps(
            [
                {
                    "start_name": "chagee_door",
                    "goal_name": "vending_machine",
                    "start_pose": [1.0, 2.0, 10.0],
                    "goal_pose": [4.0, 5.0, 20.0],
                    "trajectory": [
                        [1.0, 2.0, 101.0],
                        [2.0, 3.0, 102.0],
                        [4.0, 5.0, 103.0],
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_direct_route_uses_named_start_pose_z_only_for_first_point(tmp_path):
    path = _write_reference(tmp_path)

    trajectory, goal = load_reference_trajectory(
        path, "chagee_door", "vending_machine"
    )

    assert trajectory == [
        [1.0, 2.0, 10.0],
        [2.0, 3.0, 102.0],
        [4.0, 5.0, 103.0],
    ]
    assert goal == (4.0, 5.0, 20.0)


def test_reversed_route_uses_named_start_pose_z_only_for_first_point(tmp_path):
    path = _write_reference(tmp_path)

    trajectory, goal = load_reference_trajectory(
        path, "vending_machine", "chagee_door"
    )

    assert trajectory == [
        [4.0, 5.0, 20.0],
        [2.0, 3.0, 102.0],
        [1.0, 2.0, 101.0],
    ]
    assert goal == (1.0, 2.0, 10.0)
