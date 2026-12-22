import numpy as np
from scipy.spatial import cKDTree

from forks import candidates
from ray_steps import closest


def test_choice_must_be_on_the_next_turn_not_just_nearby():
    points = np.tile([40.0, 50.0, 50.0], (33, 1))
    points[28] += [20, 0, 0]
    points[29] += [-20, 0, 0]
    points[30] += [20, 0, 0]
    points[31] += [16, 12, 0]
    points[32] += [19, 4, 0]
    turns = np.zeros(len(points))
    turns[[29, 31, 32]] = 1
    turns[30] = 2
    np.testing.assert_array_equal(candidates(points, turns), points[[0, 28, 31]][None])
    points[:, 0] += 70
    assert not len(
        candidates(points, turns)
    )  # three cubes no longer fit a single CT block


def test_many_nearby_crossings_do_not_get_extra_votes():
    query = cKDTree([[5, 0, 0]])
    rays = np.array([[0, 0, 0], [0, 500, 0], [0, 3, 0]], dtype=float)
    step = np.tile([1.0, 0.0, 0.0], (3, 1))
    hits = closest(
        query, rays, step, np.array([0, 3, 5, 7]), np.array([1, 5, 9, 3, 7, 1, 14])
    )
    np.testing.assert_allclose(hits, [[0, 0, 0], [0, 2, 5]])
