import numpy as np
import pytest

from cut_control import interrupted, tiles


def test_local_interruption_without_replacement_and_at_missing_support():
    valid = np.array([[1, 1, 1, 1, 1, 0, 1, 1]], bool)
    cut = np.array([[1, 1, 0, 0, 1, 0, 0, 0]], bool)
    group, n, k = tiles(valid, cut, 4)
    # Left block: miss both with 1 of 6 choices. Right: miss one with 2 of 3.
    assert interrupted(group[0, 2:5], n, k) == pytest.approx(1 - 1 / 6 * 2 / 3)
    assert interrupted(group[0, 5:7], n, k) == 1
    assert interrupted(group[0, :3], n, k) == 1
