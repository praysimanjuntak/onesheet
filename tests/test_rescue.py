import numpy as np
import pytest
import tifffile
from scipy.ndimage import uniform_filter
from scipy.special import expit

from rescue_ct_score import predict_hist
from rescue_data import classify, disagreements, exclude_missing, legal_tiles
from rescue_reader import PLAN, predict
from rescue_reference import compare
from rescue_review import review
from rescue_score import SCROLLS, verdict
from rescue_sources import aligned
from rescue_targets import choose, project, unique_voxels
from rescue_test_data import eligible
from rescue_v4 import filter_v4


def test_mesh_center_transform_at_full_and_half_resolution_and_partial_tiff_tiles(
    tmp_path,
):
    y, x = np.indices((80, 96))
    truth = ((y * 5 + x) % 255 + 1).astype("u1")
    for level in (0, 1):
        # Both represent the same physical grid, with L1 centers at 2*i + 0.5.
        im = truth[::2, ::2] if level else truth
        path = tmp_path / "scores.tif"
        tifffile.imwrite(path, im, tile=(32, 32))
        (correct, naive), _ = aligned(path, (20, 24), level, True)
        for r, c in ((0, 0), (3, 4), (9, 14), (19, 23)):
            pos = np.rint(
                ((np.array([r, c]) + 10.5) * 4 - 10.5 + 0.5) / (2**level) - 0.5
            ).astype(int)
            assert correct[r, c] == (im[tuple(pos)] if (pos < im.shape).all() else 0)
        assert naive[0, 0] == im[2 if level == 0 else 0, 2 if level == 0 else 0]


def test_missing_scores_do_not_vote_for_blank_and_boundary_values_are_inclusive():
    fine = np.array([0, 1, 64, 64, 64, 65, 127, 128, 128, 255, 255], "u1")
    micro = np.array([4, 1, 0, 40, 41, 20, 200, 129, 130, 255, 0], "u1")
    single, dual = classify(fine, micro)
    np.testing.assert_array_equal(single, [0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2])
    np.testing.assert_array_equal(dual, [0, 1, 0, 1, 0, 0, 0, 0, 2, 2, 0])
    scores = np.full((3, len(dual)), 128, "u1")
    scores[0, 1] = 0
    scores[1, 8] = 127
    np.testing.assert_array_equal(
        disagreements(dual, scores), [-1, -1, -1, 3, -1, -1, -1, -1, 1, 0, -1]
    )


def test_no_ct_column_has_neither_a_target_nor_a_disagreement():
    ct = np.zeros((2, 17, 1, 2), "u1")
    ct[:, -1, :, 1] = 1
    labels = np.array([[[1, 1]], [[2, 2]]], "u1")
    votes = np.array([[[0, 2]], [[3, 1]]], "i1")
    exclude_missing(ct, labels, votes)
    np.testing.assert_array_equal(labels, [[[0, 1]], [[0, 2]]])
    np.testing.assert_array_equal(votes, [[[-1, 2]], [[-1, 1]]])


def test_validation_draw_ignores_class_and_partial_tiles():
    lab = np.zeros((240, 260), "u1")
    lab[:64, :128] = 1
    lab[64:128, 128:256] = 2
    lab[128:] = 1
    rc, chips = eligible(lab)
    np.testing.assert_array_equal(rc, [[0, 0], [0, 128]])
    np.testing.assert_array_equal(chips[1], lab[:128, 128:256])
    lab[0, 0] = 0
    np.testing.assert_array_equal(eligible(lab)[0], [[0, 128]])


def test_ct_resampling_preserves_arms_and_class_within_each_tile():
    labels = np.array([[[2, 1, 0]], [[1, 2, 0]]], "u1")
    right = np.where(labels == 2, 3.0, -3.0)
    scores = np.stack([right, -right, right])
    point, boot = predict_hist(labels, scores, np.random.default_rng(9))
    np.testing.assert_allclose(point["ap"], [1, 0.5, 1])
    np.testing.assert_allclose(boot, np.broadcast_to(point["ap"], boot.shape))


def test_review_matches_each_direction_excluding_missing_and_unannotated():
    scores = np.array(
        [
            [40, 150, 160, 2, 0, 50],
            [40, 40, 180, 210, 10, 40],
            [31, 127, 210, 128, 70, 90],
            [128, 255, 64, 1, 250, 160],
        ],
        "u1",
    )
    support = np.array([1, 1, 1, 1, 1, 0], bool)
    a, b = review(scores, support)
    for (ink, candidates, ids, rankings), offset in ((a, 0), (b, 2)):
        assert ink == bool(offset)
        np.testing.assert_array_equal(candidates, [offset, offset + 1])
        np.testing.assert_array_equal(ids, [offset])
        assert all(len(r) == 1 and r[0] in candidates for r in rankings)
        assert rankings[0][0] == rankings[1][0] == offset + 1


def test_v4_veto_preserves_calls_and_removes_the_opposing_score_not_the_uncertain_call():
    scores = np.zeros((4, 128, 128), "u1")
    scores[:, 0, :6] = [
        [20, 160, 230, 100, 80, 0],
        [20, 160, 230, 100, 80, 40],
        [30, 127, 225, 128, 40, 47],
        [240, 100, 20, 120, 254, 230],
    ]
    visible = np.ones((128, 128), bool)
    visible[0, 4] = False
    control, filtered = filter_v4(scores, visible)
    np.testing.assert_array_equal(control[0, :6], [1, 0, 2, 0, 0, 0])
    np.testing.assert_array_equal(filtered[0, :6], [0, 1, 0, 2, 0, 0])
    assert not control[1:].any() and not filtered[1:].any()
    with pytest.raises(ValueError, match="four uint8 maps"):
        filter_v4(scores[:3], visible)


def test_entire_crop_must_clear_physical_split_and_avoid_mesh_holes():
    y, x = np.indices((8, 8))
    g = np.stack(
        [20 * x + 100, 20 * y + 200, np.full_like(x, PLAN["z_stop"] - 11)], -1
    ).astype("f4")
    assert list(legal_tiles(g)) == [(0, 0)]
    p, n, good = project(g, np.array([[0, 0], [127, 127]]))
    np.testing.assert_allclose(p[:, 1:], [[200.5, 100.5], [327.5, 227.5]], atol=1e-4)
    assert good.all() and (n[:, 0] > 0.999).all()
    g[-1, -1, 2] = PLAN["z_stop"] - 9.5
    assert not list(legal_tiles(g))
    g[-1, -1] = -1
    assert not list(legal_tiles(g))


def test_rounded_aliases_are_all_removed_across_chips():
    p = np.array([[1, 1, 2.5], [2, 1, 8], [1, 1, 1.8], [2, 1, 9]])
    np.testing.assert_array_equal(unique_voxels(p), [False, True, False, True])


def test_hard_draw_keeps_same_budget_without_copies_or_relabeling():
    eligible = np.arange(2000)
    paired = eligible[200:1600]
    votes = np.zeros(len(eligible), "i1")
    votes[600:900] = 3
    draws = choose(eligible, paired, votes, np.random.default_rng(15))
    for draw in draws:
        assert len(np.unique(draw)) == len(draw) == 512
    assert np.isin(draws[1:], paired).all()
    assert (votes[draws[2]] == 3).sum() >= 256
    assert (votes[draws[1]] == 3).sum() < 256


def test_same_tile_class_budget_and_registration_common_support():
    rc = np.column_stack((np.zeros(9, int), [1, 2, 3, 4, 5, 6, 7, 128, 129]))
    y = np.array([1, 0, 0, 1, 1, 0, 1, 1, 0], bool)
    f = np.array([205, 220, 4, 5, 0, 129, 200, 210, 155], "u1")
    m = np.array([150, 80, 30, 30, 40, 0, 5, 140, 5], "u1")
    result, (ranked, dual) = compare(rc, y, f, m, f[::-1], m[::-1])
    np.testing.assert_array_equal(ranked, [0, 2, 1, 1, 0, 0, 0, 2, 0])
    np.testing.assert_array_equal(dual, [2, 0, 1, 1, 0, 0, 0, 2, 0])
    assert result["confidence_errors"] == 2 and result["errors"] == 1
    assert result["expected_uniform"] == pytest.approx(1 + 1 / 3 + 1 / 2)


def test_predict_preserves_mask_and_uses_neighbors_across_strip_boundary():
    a = np.full((410, 51), 80, "u1")
    b = a.copy()
    a[192:] = 200
    b[:60, :10] = 0
    weights = np.zeros(5 + 5 * len(PLAN["windows"]))
    weights[5] = 1
    result = predict(a, b, {"one": weights})["one"]
    valid = b > 0
    mass = uniform_filter(valid.astype(float), 9, mode="constant")
    expected = uniform_filter(a * valid / 255.0, 9, mode="constant") / np.maximum(
        mass, 1e-5
    )
    assert not result[~valid].any()
    np.testing.assert_allclose(result[valid], expit(expected[valid]) * 65535, atol=1)
    with pytest.raises(ValueError, match="co-registered"):
        predict(a, b[:, 1:], {"one": weights})


def test_success_cannot_be_obtained_by_erasing_one_scroll():
    metrics = {k: {"ap": 0.6, "fpr": 0.14} for k in ("reader", "argus", "mean", "fine")}
    metrics["consensus"] = {"ap": 0.61, "fpr": 0.14}
    s = {k: metrics.copy() for k in (*SCROLLS, "equal_scroll")}
    assert verdict(s)["recommend"]
    s["1447"]["consensus"] = {"ap": 0.58, "fpr": 0.09}
    assert not verdict(s)["recommend"]
