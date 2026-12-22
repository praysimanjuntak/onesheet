import numpy as np
import pytest

from bridge import links, normals


def test_crossing_a_layer_is_not_a_shortcut():
    # Parallel XY planes. Equidistant candidates differ only by which layer they reach.
    z = np.arange(19)[:, None, None]
    patch = np.broadcast_to((z % 9 < 4) * 180, (19, 19, 19)).astype("u1")
    xyz = np.array([[9, 9, 9], [24, 9, 9], [21, 9, 18], [22, 9, 9]])
    axis, strength = normals(np.stack([patch, patch, patch, patch * 0]))
    pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 0]])
    axis[1] *= -1
    assert links(xyz, pairs, axis, strength).tolist() == [True, False, False, True]
    with pytest.raises(ValueError):
        normals(patch[None, :-1])


def test_bridge_length_and_bend_limits():
    xyz = np.array(
        [[0, 0, 0], [5.9, 0, 0], [6, 0, 0], [32, 0, 0], [32.1, 0, 0], [8, 0, 0]]
    )
    axis = np.array([[0, 0, 1]] * 5 + [[0, 1, 0]], float)
    pairs = np.array([[0, i] for i in range(1, 6)])
    assert links(xyz, pairs, axis, np.ones(6)).tolist() == [
        False,
        True,
        True,
        False,
        False,
    ]
