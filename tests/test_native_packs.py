import numpy as np

from native_packs import subset
from split74 import cube


def test_scroll_slice_reorders_point_ids_without_reversing_the_gap_arms():
    specs = [
        {"site": "0139_2_1_2", "scroll": "0139", "segments": ["x"]},
        {"site": "0814_1_0_0", "scroll": "0814", "segments": ["a", "b"]},
        {"site": "0814_2_0_0", "scroll": "0814", "segments": ["b"]},
    ]
    v = np.array([[1, 2, 3], [8, 10, 10], [8, 10, 15], [9, 4, 3]], "u1")
    data = {
        "points_zyx": v.astype("f4")
        + np.array([[256, 128, 256], [128, 0, 0], [128, 0, 0], [256, 0, 0]], "f4"),
        "normals_zyx": np.tile([1.0, 0.0, 0.0], (4, 1)),
        "voxel_zyx": v,
        "point_id": np.array([3, 1, 5, 8]),
        "ink": np.array([0, 1, 0, 1]),
        "offsets": np.array([0, 1, 3, 4]),
        "segment": np.array([0, 1, 0, 0]),
        "extra_offsets": np.array([0, 0, 1, 1]),
        "extra_parent": np.array([[1, 2, 1]]),
        "extra_voxel_zyx": np.array([[[7, 1, 10], [12, 10, 15], [12, 10, 10]]]),
        "extra_gray": np.array([[80, 44, 46]]),
        "step": np.array([4]),
    }
    d = subset(data, specs, "0814")
    np.testing.assert_array_equal(d["point_id"][d["air_parent"]], [[1, 5]])
    np.testing.assert_array_equal(d["air_gray"], [[46, 44]])
    for gap, expected in [(None, [-1, -1]), ("ink", [0, -1]), ("blank", [-1, 0])]:
        y = cube(d, "0814_1_0_0", gap=gap)
        np.testing.assert_array_equal(y[12, 10, [10, 15]], expected)
        np.testing.assert_array_equal(y[8, 10, [10, 15]], [1, 0])
        assert np.count_nonzero(cube(d, "0814_2_0_0", gap=gap) >= 0) == 1
