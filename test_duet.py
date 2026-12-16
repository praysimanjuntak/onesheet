import numpy as np
import pyarrow as pa
import pytest
import torch
import zarr

from duet import links, narrow
from duet_ct import resolved
from duet_fixed import capped
from duet_results import competing_peaks, plane_smooth
from duet_score import bootstrap, evaluate, sample_volume
from duet_volume import groups
from soft import quarters, uniform_control
from v3_reader import anchored


def panel():
    return pa.table(
        {
            "a_ink": [1, 0, 1, 0],
            "b_ink": [0, 1, 1, 0],
            "a_narrow": [True, False, False, False],
            "b_narrow": [False] * 4,
            "gap_votes": [4, 3, 5, 2],
            "distance": [12.0, 24.0, 40.0, 56.0],
            "block": [0, 0, 1, 1],
        }
    )


def test_global_cutoff_and_orientation_with_no_positive_in_stratum():
    p = np.array([[0.7, 0.6], [0.4, 0.9], [0.8, 0.6], [0.7, 0.3]])
    rows = {(r["target"], r["stratum"]): r for r in evaluate(panel(), p)}
    q = rows[0.7, "all"]
    assert (
        q["cut"],
        q["achieved"],
        q["neighbor_error"],
        q["both_recovered"],
        q["blank_pair_error"],
    ) == (0.7, 0.75, 0, 0, 1)
    assert rows[0.7, "40-56"]["cut"] == 0.7
    assert rows[0.8, "all"]["neighbor_error"] == 0.5
    assert rows[0.8, "one_gap"]["both_recovered"] == 1
    assert rows[0.8, "uncertain"]["narrow_recall"] is None
    assert rows[0.8, "24-40"]["blank_pair_error"] is None


def test_abstention_is_not_a_true_blank_and_unreachable_recall_stays_missing():
    usable = np.full((4, 2), True)
    usable[0] = False
    p = np.array([[0.7, 0.1], [0.2, 0.9], [0.8, 0.9], [0.1, 0.1]])
    rows = [r for r in evaluate(panel(), p, usable) if r["stratum"] == "all"]
    assert rows[0]["neighbor_error"] == 0.5 and rows[0]["narrow_recall"] == 0
    assert rows[0]["ap"] is None and rows[1]["cut"] is None
    assert rows[1]["both_recovered"] is None and rows[1]["ink_coverage"] == 0.75
    with pytest.raises(ValueError, match="finite"):
        evaluate(panel(), np.full_like(p, np.nan))


def test_paired_resampling_recomputes_cut_with_intact_ties():
    s = np.array([[0.7, 0.7], [0.2, 0.9], [0.8, 0.6], [0.1, 0.1]])
    tab = panel()
    draws = bootstrap(tab, s, 37)
    for k, counts in enumerate(
        np.random.default_rng(37).multinomial(2, [0.5, 0.5], size=1000)[:12]
    ):
        idx = np.repeat([0, 1], counts)[:, None] * 2 + [0, 1]
        idx = idx.ravel()
        observed = next(
            r
            for r in evaluate(tab.take(idx), s[idx])
            if r["target"] == 0.8 and r["stratum"] == "all"
        )
        for name, values in draws.items():
            expected = observed[name]
            assert np.isnan(values[k]) if expected is None else values[k] == expected


def test_blank_error_budget_does_not_split_ties():
    hist = np.array([[8, 2, 0], [0, 3, 2]])
    assert capped(hist, 0.10) == (0, 0.4)
    assert capped(hist, 0.20) == (0.2, 1.0)
    assert capped(hist[:, ::-1], 0.1) == (0.0, 0.0)


def test_support_survives_crop_boundaries_and_conflicts_do_not_create_labels():
    a = np.ones((532, 24), "u1")
    a[500, 12] = 0
    a[511, 12] = 2
    f = np.zeros((133, 6), "u1")
    f[110, 2] = 3
    q = quarters(a, f)
    assert q[500, 12] == 0 and q[511, 12] == 1 and q[512, 12] == 1
    assert q[514, 12] == 2 and q[516, 12] == 3
    assert q[519, 12] == 3 and q[520, 12] == 4
    assert q[441, 8] == 1 and q[441, 12] == 4
    x = torch.zeros(4, requires_grad=True)
    loss = anchored(
        x, torch.tensor([2, 2, 0, 1]), torch.zeros(4), 0, torch.tensor([1, 4, 4, 2])
    )
    loss.backward()
    assert x.grad[1] == 4 * x.grad[0] and x.grad[2] == 0 and x.grad[3] == -2 * x.grad[0]


def test_uniform_control_matches_class_budget_without_replacement_or_quarantined_points():
    q = np.array([4, 0, 1, 2, 3, 0], "u1")
    for budget in (0, 2, 4):
        selected = np.arange(len(q)) < budget
        control = uniform_control(q, selected, np.random.default_rng(49))
        assert control.sum() == budget
        assert not control[q == 0].any()


def test_narrow_requires_blank_on_both_sides_not_missing_supervision():
    y = np.array([[1, 2, 2, 1], [1, 2, 2, 0], [0, 2, 2, 1], [2, 2, 2, 2]], "u1")
    assert np.argwhere(narrow(y)).tolist() == [[0, 1], [0, 2]]
    np.testing.assert_array_equal(narrow(y.T), narrow(y).T)


def test_profile_excludes_flat_and_intervening_material():
    a = np.zeros((3, 65), "f4")
    a[:2, 5:12] = 155
    a[:2, 51:61] = 145
    a[1, 28:36] = 160
    assert resolved(a, np.array([25.0, 25.0, 25.0])).tolist() == [True, False, False]
    b = np.zeros((3, 17), "f4")
    b[0, 2:5] = b[0, 11:14] = 190
    b[1, 2:15] = 190
    assert competing_peaks(b).tolist() == [True, False, False]
    support = np.zeros((56, 56), bool)
    support[10:45, 10:45] = True
    smoothed = plane_smooth(support.astype("f4") * 0.7, support, 9.366)
    np.testing.assert_allclose(smoothed[support], 0.7, atol=1e-6)


def test_parallel_faces_not_close_duplicate_or_oblique_neighbor():
    a = {
        "xyz": np.array([[1, 1, 1], [50, 1, 1], [100, 1, 1]], float),
        "n": np.tile([0, 0, 1.0], (3, 1)),
    }
    b = {"xyz": np.array([[1, 1, 25], [50, 1, 4], [106, 1, 25]], float), "n": a["n"]}
    i, j, _ = links(a, b)
    assert i.tolist() == j.tolist() == [0]


def test_absolute_zyx_origin_and_chunked_gather(tmp_path):
    data = np.arange(6 * 7 * 8).reshape(6, 7, 8)
    table = pa.table(
        {
            "a_x": [19.0, 14.0],
            "a_y": [16.0, 15.0],
            "a_z": [15.0, 11.0],
            "b_x": [14.0, 12.0],
            "b_y": [12.0, 11.0],
            "b_z": [10.0, 12.0],
        }
    )
    store = zarr.open_array(
        tmp_path / "pred.zarr",
        mode="w",
        shape=data.shape,
        dtype=data.dtype,
        chunks=(3, 3, 4),
    )
    store[:] = data
    for v in (data, store):
        np.testing.assert_array_equal(
            sample_volume(table, v, (10, 11, 12)),
            [[data[5, 5, 7], data[0, 1, 2]], [data[1, 4, 2], data[2, 0, 0]]],
        )
        with pytest.raises(ValueError, match="cover"):
            sample_volume(table, v, (11, 11, 12))


def test_point_grid_does_not_follow_labels_or_mate():
    p = np.array([[127, 128, 150], [128, 128, 150], [129, 128, 150]])
    boxes, counts = groups(p)
    assert len(boxes) == 2
    for (lo, hi), ids in zip(boxes, counts, strict=True):
        assert ((p[ids] - lo >= 32) & (hi - p[ids] > 32)).all()
