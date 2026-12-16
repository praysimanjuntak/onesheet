import numpy as np
import pytest

from ct_boxes import assemble
from depth_data import calibrate, contrast, disjoint, select_shift
from depth_duet import orientation, score_points
from depth_rays import trace
from pairs import entry_offsets


def test_calibration_excludes_entire_z_layer_and_other_scrolls():
    rows = []
    curves = {}
    for i, (obj, z, peak) in enumerate(
        [("a", 1, 0), ("a", 1, 0), ("a", 2, 8), ("b", 1, 4), ("b", 2, 4), ("a", 4, 3)]
    ):
        rows.append(
            {
                "scroll": obj,
                "index": [z, i, 0],
                "site": str(i),
                "split": "train" if z < 4 else "test",
            }
        )
        curves[str(i)] = np.eye(9)[peak] * (1000 if z == 4 else 1)
    result = calibrate(rows, curves)
    assert result["a", 1]["delta2"] == 4
    assert result["a", 2]["delta2"] == -4
    assert result["a", None]["delta2"] == -4
    assert result["b", None]["delta2"] == 0
    assert select_shift(np.array([0, 0, 0, 1, 0, 1, 0, 0, 0])) == -1
    assert select_shift(np.array([0, 0, 0, 0.04, 0, 0, 0, 0, 0])) == 0


def test_calibration_weights_segments_not_pixel_counts():
    y = np.repeat([0, 1, 0, 1, 0, 1], [16, 16, 40, 40, 15, 15])
    seg = np.repeat([0, 1, 2], [32, 80, 30])
    v = np.full((len(y), 25), 100 * 256, "u2")
    v[:, 12] += np.where(y == 1, np.choose(seg, [2, 6, 100]), 0).astype("u2") * 256
    full = np.ones(len(y), bool)
    assert contrast(v, seg, y, full)[4] == 4
    assert contrast(v, seg, y, seg == 2) is None


def test_collision_discards_every_affected_id_from_both_supports():
    origin = np.array([896, 256, 128])
    a = np.array([[1.5, 2, 3], [2.5, 2, 3], [3, 2, 3], [4, 2, 3], [5, 2, 3]]) + origin
    b = np.array([[1, 2, 3], [2, 2, 3], [3.5, 2, 3], [4, 2, 3], [6, 2, 3]]) + origin
    keep, moved = disjoint(a, b, origin)
    assert keep.tolist() == [False, False, False, False, True]
    assert moved[keep].tolist() == [True]
    b[-1, 0] = origin[0] + 127.5
    with pytest.raises(ValueError):
        disjoint(a, b, origin)


def test_ray_uses_xyz_against_zyx_and_preserves_half_steps_across_a_seam():
    def block(key):
        x = key[2] * 128 + np.arange(128, dtype="u1")
        return np.broadcast_to(x, (128, 128, 128))

    ct = assemble((np.array([10, 10, 118]), np.array([30, 30, 139])), block)
    v = trace(ct, np.array([[10.0, 10.0, 10.0]], "f4"), np.array([[-1.0, 0, 0]], "f4"))
    np.testing.assert_array_equal(v[0], (128 - np.arange(-12, 13) / 2) * 256)


def test_reversing_the_signed_query_does_not_change_its_physical_score():
    v = np.where(np.arange(37) < 18, 22, 157).astype("u2") * 256
    rays = np.stack([v, v[::-1]])
    sign, means = orientation(rays, np.array([0, 1]))
    assert sign.tolist() == [1, -1] and means[0] == -means[1]
    beta = np.zeros(36)
    beta[3] = 1
    score = score_points(rays, sign, 4, {"entry": beta})
    np.testing.assert_allclose(score["entry@depth"], (157 - 96) / 40)
    np.testing.assert_allclose(score["entry@entry"], (22 - 96) / 40)
    d, _, _ = entry_offsets(v[None, 6:31:2].astype("f4") / 256)
    assert d[0] == 0.5
