import numpy as np
import pytest

from frontier import corner_counts


def test_shared_corner_is_not_a_safe_hole():
    ok = np.ones((3, 4), bool)
    ok[1, 1] = False
    ok[2, 3] = False
    switched = np.zeros_like(ok)
    switched[1, 1] = True
    good, jumps = corner_counts(ok, switched)
    assert good.tolist() == [[3, 3, 4], [3, 3, 3]]
    assert np.argwhere((good == 3) & (jumps == 0)).tolist() == [[1, 2]]
    with pytest.raises(ValueError):
        corner_counts(ok, switched[:-1])
