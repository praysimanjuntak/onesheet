import numpy as np
import pytest

from fusion import load_map, mix, pair_moments, solve
from fusion_data import matched
from fusion_score import decide as decide_fusion
from shift import KEYS, fit, moments
from shift_score import decide


def test_fit_matches_direct_ridge_with_stock_holes_and_no_implicit_negatives():
    f = np.array([[[2.0, 5.0], [1.0, 3.0]], [[1.0, 3.0], [0.0, 4.0]]])
    m = np.array([[[0, 2], [1, 0]], [[2, 0], [0, 1]]])
    b = np.array([0.8, -0.1, -0.4])
    gram, rhs = moments(f, m, b)
    w = fit(gram[None], rhs[None], b, 0.1)
    x = np.column_stack((f.reshape(2, 4).T, np.ones(4)))
    for i, mask in enumerate(m.reshape(2, 4)):
        y = x @ b
        y[mask == 2] = np.log(3.0)
        y[mask == 1] = -np.log(3.0)
        expected = np.linalg.lstsq(
            np.vstack([x, np.sqrt(0.4) * np.eye(3)]),
            np.r_[y, np.sqrt(0.4) * b],
            rcond=None,
        )[0]
        np.testing.assert_allclose(w[i], expected, atol=1e-6)
    np.testing.assert_allclose(w[2], b + w[1] - w[0], atol=1e-6)
    np.testing.assert_allclose(
        fit(gram[None], np.zeros_like(rhs)[None], b, 0.1), np.tile(b, (3, 1))
    )


def test_primary_gain_cannot_override_single_scroll_fpr_regression():
    views = {"a": "0841", "b": "1447", "c": "0306B", "d": "0846B"}
    rows = [
        {
            "sid": s,
            "model": k,
            "ap": 0.8 if k.startswith("difference") else 0.7,
            "auc": 0.9,
            "fpr": 0.12,
        }
        for s in views
        for k in ["stock", *KEYS]
    ]
    assert decide(rows, views)["recommend"]
    for r in rows:
        if r["sid"] == "c" and r["model"].startswith("difference"):
            r["fpr"] = 0.13
    assert not decide(rows, views)["recommend"]


def test_pair_solver_matches_explicit_ridge_and_rejects_exact_inverse():
    x = np.array([[[1.0, 0.9, 0.3, 0.1, 0.8]], [[0.0, 0.1, 0.4, 0.9, 0.3]]])
    labels = np.array([[2, 2, 1, 1, 0]])
    g, h = pair_moments(x, labels)
    all_pairs = np.array([x[:, 0, i] - x[:, 0, j] for i in (0, 1) for j in (2, 3)])
    np.testing.assert_allclose(g, all_pairs.T @ all_pairs / 4)
    np.testing.assert_allclose(h, all_pairs.mean(0))
    # An anti-correlated reader can still reduce variance. Only the exact inverse must be dropped.
    direct = np.linalg.lstsq(
        np.vstack([all_pairs, 0.2 * np.eye(2)]), [1, 1, 1, 1, 0, 0], rcond=None
    )[0]
    assert (direct > 0).all()
    np.testing.assert_allclose(solve(g, h), direct / direct.sum())
    x[1] = 1 - x[0]
    g, h = pair_moments(x, labels)
    np.testing.assert_allclose(solve(g, h), [1.0, 0.0])
    with pytest.raises(ValueError):
        solve(g, np.zeros(2))


def test_matching_preserves_counts_and_refuses_absent_ct_or_a_flipped_target():
    fine = np.array([0, 1, 64, 65, 127, 128, 255], "u1")
    label = np.array([0, 1, 0, 0, 0, 0, 2], "u1")
    rng = np.random.default_rng(3)
    valid = np.array([1, 1, 0, 1, 1, 0, 1], bool)
    np.testing.assert_array_equal(matched(fine, label, valid, rng), label)
    with pytest.raises(ValueError):
        matched(fine, label, np.zeros_like(valid), rng)
    label[1], label[-1] = 2, 1
    with pytest.raises(ValueError):
        matched(fine, label, valid, rng)


def test_fusion_does_not_replace_argus_if_one_object_suffers():
    views = {k: k for k in ("0841", "1447", "0306B", "0846B")}
    models = ["argus_v3", "mean5", "single", "dual"]
    rows = [
        {
            "sid": s,
            "model": m,
            "ap": 0.8 if m == "dual" else 0.7,
            "auc": 0.9,
            "fpr": 0.2,
        }
        for s in views
        for m in models
    ]
    assert decide_fusion(rows, views, models)["recommend"]
    rows[-1]["ap"] = 0.68
    result = decide_fusion(rows, views, models)
    assert not result["recommend"]
    assert (
        result["equal_object"]["dual"]["ap"] > result["equal_object"]["argus_v3"]["ap"]
    )


def test_native_scores_keep_the_full_uint16_range_and_grid(tmp_path):
    path = tmp_path / "prob.npy"
    np.save(path, np.array([[0, 32768, 65535], [1, 0, 0]], "u2"))
    np.testing.assert_allclose(
        load_map(path), [[0, 32768 / 65535, 1], [1 / 65535, 0, 0]]
    )
    np.save(path, np.ones((1, 2, 3), "f4"))
    with pytest.raises(ValueError, match="two-dimensional"):
        load_map(path)


def test_map_order_and_invalid_numeric_inputs():
    w = [0, 0.25, 0.75, 0, 0]
    x = np.arange(5, dtype="f4")[:, None, None] / 4
    assert mix(x, w).item() == 0.4375
    bad = list(x)
    bad[0] = np.zeros((2, 2), "f4")
    with pytest.raises(ValueError, match="unaligned"):
        mix(bad, w)
    x[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        mix(x, w)
