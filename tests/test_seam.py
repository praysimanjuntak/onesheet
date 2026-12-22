import numpy as np

from seam import accept


def test_close_monotone_face_not_nearest_alone():
    delta = np.array(
        [[2, 0, 1], [2, 0, 1], [0, 0, 2], [4, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1]],
        float,
    )
    a = np.broadcast_to([0.0, 0.0, 1.0], delta.shape).copy()
    b = -a.copy()
    b[4] = 0
    b[5] = [0, 1, 0]
    b[6, 2] = np.nan
    mutual = np.ones(len(delta), bool)
    mutual[1] = False
    assert accept(delta, a, b, mutual).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
