import numpy as np
import pytest

from field import METHODS, predict, regions, separate, starts
from field_score import compare, summary, verdict


def test_last_aligned_tile_covers_every_native_pixel_and_preserves_orientation():
    assert list(starts(256)) == [0]
    assert list(starts(449)) == [0, 192, 193]
    assert list(starts(640)) == [0, 192, 384]
    keep = np.zeros((449, 449), bool)
    keep[0, 0] = keep[1, -1] = keep[-1, 1] = keep[-1, -1] = True
    ct = np.zeros((17, *keep.shape), "u1")
    ct[3, :, ::2] = 100
    assert list(regions(keep)) == [(0, 0), (0, 193), (193, 0), (193, 193)]
    m = predict(ct, keep, [lambda x: x[0, 0, 3], lambda x: x[0, 0, 12]])
    assert (m[0, [0, 1, 3]] > 0.95).all() and m[0, 2] < 0.5 and (m[1] < 0.5).all()
    with pytest.raises(ValueError, match="invalid tile"):
        predict(ct, keep, [lambda x: np.full((256, 256), np.nan)])


def test_removed_context_uses_all_contributing_tiles_including_partial_overlap():
    k = np.ones((512, 832), bool)
    k[0, 741] = False
    outside = separate(k, (0, 0))
    assert not outside[:448, :448].any()
    assert outside[448, 447] and outside[447, 448] and not outside[0, 741]
    assert not separate(np.ones((512, 512), bool), (192, 64)).any()


@pytest.mark.parametrize("size", [128, 384])
def test_mini_is_fixed_size_when_the_reader_tile_changes(size):
    keep = np.ones((800, 856), bool)
    mini = (256, 128)
    chip = np.zeros_like(keep)
    chip[256:512, 128:384] = True
    expected = keep.copy()
    for y, x in regions(keep, size):
        region = np.s_[y : y + size, x : x + size]
        if chip[region].any():
            expected[region] = False
    np.testing.assert_array_equal(separate(keep, mini, size), expected)


def test_constant_offset_does_not_hide_a_threshold_regression():
    truth = np.array([2, 2, 2, 2, 2, 1, 1, 1], "u1")
    high = np.array([0.7, 0.6, 0.55, 0.5, 0.4, 0.49, 0.409, 0.2], dtype="f4")
    rows = list(compare(truth, [high, high + np.float32(0.1), high]))
    assert rows[1]["ap_delta"] == 0 and rows[1]["fp_delta"] == 0
    assert rows[1]["fixed_tp_delta"] == 1 and rows[1]["fixed_fp_delta"] == 2
    assert rows[2]["fixed_fp_delta"] == 0


def test_opposite_signed_deltas_cannot_cancel_or_overweight_overlapping_views():
    views = {"a": "1", "b": "1", "c": "2"}
    rows = [
        {
            "sid": s,
            "method": m,
            "ap": 0.6 + d,
            "ap_delta": d,
            "fpr": 0.25 + d,
            "fpr_delta": d,
            "auc": 0.7,
        }
        for s in views
        for m in METHODS
        for d in [
            (
                0
                if m == "fp32" or s == "c"
                else (1 if s == "a" else -1) * (0.2 if m == "static" else 0.1)
            )
        ]
    ]
    info = summary(rows, views)
    assert info["equal_scroll"]["static"]["abs_ap"] == pytest.approx(0.1)
    assert info["equal_scroll"]["static"]["ap_delta"] == 0
    g = {str(i): info for i in range(5)}
    assert verdict({"full": g, "outside_mini": g})["passes"]
    assert not verdict(
        {
            "full": g,
            "outside_mini": {"a": summary([dict(r, ap_delta=0) for r in rows], views)},
        }
    )["passes"]
    with pytest.raises(ValueError, match="duplicate"):
        summary(rows + rows[:1], views)
