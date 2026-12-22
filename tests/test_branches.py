import pytest

from branch_score import branch_pairs


def test_only_once_per_observed_connection():
    a, b = [140, 120, 100], [180, 120, 100]
    forward = {
        "branch_file": "b",
        "control_point_position": a,
        "branch_control_point_position": b,
    }
    reverse = {
        "branch_file": "a",
        "control_point_position": b,
        "branch_control_point_position": a,
    }
    fs = {
        "a": {
            "branches": [
                {**forward, "pending": True},
                {**forward, "branch_file": "absent"},
            ],
            "adjacent_branches": [forward],
        },
        "b": {"adjacent_branches": [reverse]},
    }
    xyz, adjacent = branch_pairs(fs)
    assert xyz.tolist() == [[[35, 30, 25], [45, 30, 25]]] and adjacent.tolist() == [
        True
    ]
    fs["b"] = {"branches": [reverse]}
    with pytest.raises(ValueError):
        branch_pairs(fs)
