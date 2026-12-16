import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from background import compare_background
from core_check import count, witness_check
from core_data import interior, neighbors, pixel_centers
from core_export import keep_labels
from fresh import picture_uv, sample_mesh
from mask_check import area_at
from selector import choose, pooled, quota
from v3_reader import anchored


def test_a_hole_and_an_opposing_class_each_break_homogeneity():
    a = np.full((50, 70), 2, "u1")
    a[10, 10] = 0
    a[30, 50] = 1
    b = interior(a)
    assert b[18, 18] == 0 and b[19, 19] == 2
    assert b[22, 42] == 0 and b[21, 41] == 2 and b[30, 50] == 0
    assert not b[:8].any() and not b[:, -8:].any()


def test_native_pixel_coordinates_survive_very_wide_canvases():
    rc = np.array([[1349, 12944], [0, 8192]], dtype=np.int16)
    np.testing.assert_array_equal(pixel_centers(rc), [[5397, 51777], [1, 32769]])


def test_witness_requires_mutual_nearest_and_consistent_normal():
    a = {
        "xyz": np.array([[1, 1, 1], [10, 10, 10], [20, 20, 20]]),
        "n": np.tile([0, 0, 1], (3, 1)),
    }
    b = {
        "xyz": np.array([[1, 1, 3], [1, 1, 2], [10, 10, 12], [20, 20, 24]]),
        "n": np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, 1]]),
    }
    i, j, d = neighbors(a, b, cKDTree(a["xyz"]))
    assert i.tolist() == [0] and j.tolist() == [1] and d.tolist() == [1.0]


def test_excluded_or_mismatched_stos_tie_never_relabels_ink():
    mask = np.array([[2, 0, 1], [1, 2, 0], [0, 2, 1]])
    ids = np.array([[0.5, 0.5], [0.5, 1.5], [1.5, 1.5]])
    assert keep_labels(mask, ids, np.ones(3)).tolist() == [True, False, False]


def test_ignored_truth_and_abstention_are_not_correct_negatives():
    target = np.array([1, 1, 0, 0, 1], bool)
    keep = np.array([1, 1, 1, 1, 0], bool)
    report = count(target, keep, np.array([2, 0, 1, 0, 1], "u1"))
    assert report["n"] == 2 and report["tn"] == 1 and report["fn"] == 0
    assert report["ink_recovered"] == report["negative_coverage"] == 0.5


def test_cross_view_audit_counts_both_reference_classes_separately():
    pairs = [{"a_ink": "1", "b_ink": "0", "distance": d} for d in (1, 2, 3, 4)]
    out = witness_check(pairs, {"a": [2, 1, 0, 2], "b": [1, 1, 2, 1]})
    assert out["agree"]["incorrect_endpoints"] == 1
    assert out["conflict"] == {
        "pairs": 1,
        "different_references": 1,
        "incorrect_endpoints": 0,
    }


def test_mask_gate_not_flippable_and_preserves_anchor_gradient():
    x = torch.tensor([2.0, 0.0, 0.0], requires_grad=True)
    loss = anchored(x, torch.tensor([0, 1, 2]), torch.zeros(3), 0.1)
    loss.backward()
    assert x.grad[0].item() == pytest.approx(0.4 / 3)
    assert x.grad[1] > 0 and x.grad[2] < 0


def test_endpoint_normals_are_taken_before_picture_row_reversal():
    meta = {"picture_frame": {"grid_full_hw": [12, 16], "offset_yx": [1, 2]}}
    uv = picture_uv(np.array([0, 5]), np.array([1, 8]), meta)
    np.testing.assert_allclose(uv, [[20 / 11, 3 / 5], [10 / 11, 2]])
    row, col = np.indices((3, 4))
    g = np.stack((col + 10, row + 20, np.ones_like(col) * 5), -1).astype("f4")
    g[2, 0] = -1
    valid, p, n = sample_mesh(g, uv)
    assert valid.tolist() == [False, True]
    np.testing.assert_allclose(p, [[12, 20 + 10 / 11, 5]])
    np.testing.assert_allclose(n, [[0, 0, 1]])


def test_noninteger_area_pooling_agrees_with_pointwise_teacher():
    a = np.zeros((559, 137), "u1")
    a[:260, :] = 201
    a[248:523, 19:95] = 93
    a[516:] = 170
    shape = (152, 36)
    rc = np.indices(shape).reshape(2, -1)
    value = area_at(a, rc, shape).reshape(shape)
    raw = np.where(value >= 128, 2, np.where(value <= 64, 1, 0))
    dy, dx = np.rint(10 * (1 - np.array(shape) / a.shape)).astype(int)
    expected = np.zeros(shape, "u1")
    expected[:-dy, :-dx] = np.where(raw[:-dy, :-dx] > 0, raw[dy:, dx:], 0)
    np.testing.assert_array_equal(pooled(a, shape), expected)


def test_background_does_not_spend_a_negative_on_ignored_or_positive_pixels():
    y = np.array([False, True, False, True, True])
    raw = np.array([1, 1, 0, 2, 1], dtype="u1")
    core = np.array([0, 1, 0, 2, 0], dtype="u1")
    trust = np.array([8, 1, 9, 10, 6], dtype="u2")
    stats, _ = compare_background((np.zeros(5, int), np.arange(5), y, raw, core, trust))
    assert stats["inside_missed_ink"] == 1 and stats["ranked_missed_ink"] == 0
    assert stats["unchanged_positives"] == 1 and stats["negatives"] == 1


def test_ranking_preserves_quotas_through_ties_and_ignores_holes():
    m = np.ones((8, 12), "u1")
    m[4:] = 2
    m[:2, :4] = 0
    rank = np.array([[[9, 5, 9], [1, 1, 1]], [[9, 9, 9], [3, 6, 7]]], dtype="u2")
    out = choose(m, rank, [10, 23])
    assert quota(out) == [10, 23] and (out[4:, 8:] == 2).all()
    assert not out[:4, 4:8].any() and not out[4:, :4].any()
    assert not np.any((out != 0) & (out != m))
    assert quota(choose(m, rank, [0, 48])) == [0, 48]
    with pytest.raises(ValueError, match="exceeds"):
        choose(m, rank, [41, 0])
