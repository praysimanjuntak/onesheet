import numpy as np
import pytest
import torch

from bench import metrics
from score import binary
from v3_data import domain
from v3_overlap import match, profiles
from v3_reader import objective, statistics, transform
from v3_score import aggregate, edges


@pytest.mark.parametrize("kind", ["ramp", "constant", "sparse"])
def test_mad_matches_percentile_clipping_and_fallback(kind):
    a = np.arange(400, dtype="u1")
    if kind == "constant":
        a[:] = 5
    if kind == "sparse":
        a[:385] = 0
    b = a.astype("f4")
    lo, hi = np.percentile(b, [1, 99])
    y = np.clip(b, lo, hi)
    med = np.median(y)
    sc = np.median(np.abs(y - med)) * 1.4826 or np.std(b) or 1.0
    p, q, m, s = statistics(a)
    np.testing.assert_allclose(
        (np.clip(b, p, q) - m) / s, (y - med) / sc, rtol=1e-5, atol=1e-6
    )


def test_letter_at_last_pixel_uses_off_stride_tile():
    valid = np.zeros((789, 990), bool)
    valid[-1, -1] = True
    valid[384, 384] = True
    start, end, tiles = domain(valid)
    used = {tuple(np.asarray(tile) + start) for tile in tiles}
    assert used == {(405, 606), (192, 192), (192, 384), (384, 192), (384, 384)}
    assert tuple(end) == valid.shape


def test_ignore_mask_cannot_steer_training_after_augmentation():
    label = torch.tensor([[0, 2, 1], [2, 1, 0], [1, 0, 2]])
    x = torch.tensor([[5.0, 1.0, -1.0], [1.0, -1.0, 10.0], [-1.0, -4.0, 1.0]])
    ref = objective(x, label, (label > 0).float())
    for i in range(8):
        y = transform(label, i)
        z = transform(x, i).detach().requires_grad_()
        loss = objective(z, y, (y > 0).float())
        loss.backward()
        torch.testing.assert_close(loss, ref)
        assert torch.all(z.grad[y == 0] == 0)
        assert torch.all(z.grad[y == 2] < 0) and torch.all(z.grad[y == 1] > 0)


def test_full_tie_counts_as_one_threshold_not_arbitrary_order():
    y = np.array([1, 0, 1, 0, 0])
    pred = np.array([8, 5, 5, 3, 1])
    hist = np.bincount(y * 10 + pred, minlength=20).reshape(2, 10)
    actual = metrics(hist)
    expected = binary(y, pred)
    assert actual["ap"] == pytest.approx(expected["ap"])
    assert actual["auc"] == pytest.approx(expected["auc"])
    assert actual["fpr"] == pytest.approx(1 / 3)


def test_edge_pairs_do_not_cross_an_unlabeled_hole():
    a = np.repeat([[1, 2], [2, 1], [1, 2]], 8, axis=1)
    a[2, 3] = 0
    for labels in (a, a.T):
        ink, paper = edges(labels)
        assert len(ink) == 2
        np.testing.assert_array_equal(labels.ravel()[ink], [2, 2])
        np.testing.assert_array_equal(labels.ravel()[paper], [1, 1])
        delta = abs(
            np.array(np.unravel_index(ink, labels.shape))
            - np.array(np.unravel_index(paper, labels.shape))
        )
        np.testing.assert_array_equal(delta.sum(0), [15, 15])


def test_no_fusion_across_separate_or_oppositely_wound_wraps():
    left = {
        "xyz": np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]]),
        "normal": np.tile([0, 0, 1], (3, 1)),
    }
    right = {
        "xyz": np.array([[0, 0, 4], [10, 0, 6], [20, 0, 1]]),
        "normal": np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1]]),
    }
    i, j = match(left, right)
    assert i.tolist() == j.tolist() == [0]


def test_depth_registration_retains_shift_but_rejects_flat_and_inverted_ct():
    a = np.zeros((3, 17), "u1")
    a[:2, 6:10] = 150
    b = np.roll(a, -3, axis=1)
    b[1] = 150 - b[1]
    keep, _, _ = profiles(a, b, np.full(3, -3.0))
    assert keep.tolist() == [True, False, False]


def test_overlapping_views_and_seen_ir_do_not_get_extra_votes():
    rows = [
        {"model": m, "scroll": s, "ap": p, "auc": p, "fpr": p, "edge": p}
        for m in ["base", "original-42", "corrected-42"]
        for s, p in [("0841", 0.6)] * 3 + [("1447", 0.9), ("1447", 0.7), ("0343P", 0.1)]
    ]
    for r in rows:
        if r["scroll"] == "0343P":
            r["edge"] = None
    result = aggregate(rows)["corrected"]
    assert result["unseen"]["ap"] == pytest.approx(0.7)
    assert result["0343P"]["edge"] is None
