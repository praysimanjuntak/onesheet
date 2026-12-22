import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from align import moved
from placement import displacement, extra_calls, probe, rotation, samples


def test_correction_undoes_a_map_drawn_too_low_and_right():
    truth = np.arange(1, 101, dtype="u2").reshape(10, 10)
    drawn = np.zeros_like(truth)
    drawn[2:, 2:] = truth[:-2, :-2]
    y, x = np.nonzero(truth)
    out = moved(drawn, (y, x), (2, 2)).reshape(10, 10)
    np.testing.assert_array_equal(out[:8, :8], truth[:8, :8])
    assert not out[8:].any() and not out[:, 8:].any()  # no wrap-around at the edges


def test_half_turn_recovers_known_axis_bias_without_moving_the_label_frame():
    a = gaussian_filter(np.random.default_rng(22).normal(size=(384, 384)), 3)
    up = shift(a, (3, -2), mode="nearest")
    back = shift(a, (-3, 2), mode="nearest")
    np.testing.assert_allclose(displacement(a, up)[0], (3, -2), atol=0.03)
    out = probe(up, back)
    np.testing.assert_allclose(out[:2], (3, -2), atol=0.03)
    np.testing.assert_allclose(out[3:], 0, atol=0.04)
    np.testing.assert_allclose(rotation(up, up)[0], (0, 0), atol=0.02)
    with pytest.raises(ValueError, match="flat"):
        rotation(np.zeros_like(a), back)


def test_exclude_partial_mini_intersections_but_allow_touching_edges():
    tiles = [[0, 0], [0, 384], [0, 639], [0, 640]]
    assert samples(tiles, [0, 384]) == {0, 3}
    assert not samples([[0, 0], [0, 128]], [0, 128])


def test_only_additions_to_both_existing_readers_count_as_new_calls():
    truth = np.array([2, 2, 2, 1, 1, 1], "u1")
    scores = {
        "reader_v3": np.array([9, 1, 0, 7, 1, 1], "u2"),
        "m4": np.array([1, 9, 1, 7, 1, 1], "u2"),
        "m6": np.array([9, 9, 9, 1, 7, 1], "u2"),
    }
    result = extra_calls(truth, scores, 1 / 3)
    assert result["m6"] == {"ink": 3, "non_ink": 1}
    assert result["m6_only"] == {"ink": 1, "non_ink": 1}
