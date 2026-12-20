import numpy as np
import pytest

from blank_score import decision, measure
from blank_selection import keep_blanks, lower_half, tiles


def test_quota_never_moves_between_tiles_or_includes_a_nonproposal():
    m = np.full((4, 259), 30000, "u2")
    pool = np.zeros_like(m, bool)
    pool[1, [5, 30, 40, 128, 256, 257, 258]] = True
    np.testing.assert_array_equal(np.argwhere(keep_blanks(pool, m)), [[1, 5], [1, 256]])
    np.testing.assert_array_equal(lower_half(np.array([5, 1, 2, 1, 1, 5])), [1, 3, 4])


def test_neighborhood_sees_across_tile_boundary_but_not_unscored_padding():
    a = np.full((24, 148), 10000, "u2")
    a[:10, :10] = 0
    b = a.copy()
    b[12, 128:] = 50000
    pool = np.zeros_like(a, bool)
    pool[12, [126, 12]] = True
    pool[15, [12, 60]] = True
    _, (x, y) = next(tiles(pool, a, b))
    np.testing.assert_array_equal(x, [10000] * 4)
    np.testing.assert_array_equal(y, [10000, 3170000 / 289, 10000, 10000])
    np.testing.assert_array_equal(
        np.argwhere(keep_blanks(pool, a, b)), [[12, 12], [15, 12]]
    )
    pool[0, 0] = True
    with pytest.raises(ValueError, match="no score"):
        keep_blanks(pool, a, b)


def test_reference_support_only_and_equal_budget_changes_match_direct_scoring():
    rng = np.random.default_rng(502)
    a, b = rng.integers(1, 65536, size=(2, 132, 178), dtype="u2")
    labels = rng.integers(3, size=a.shape, dtype="u1")
    pool = (labels > 0) & (a < 32768)
    keep = keep_blanks(pool, a, b)
    assert not (keep & ~pool).any()
    row, _ = measure(a, b, labels, 32767, rng)
    direct = np.zeros_like(pool)
    for i in (0, 128):
        for j in (0, 128):
            sl = np.s_[i : i + 128, j : j + 128]
            ids = np.flatnonzero(pool[sl])
            wanted = len(ids) // 2
            assert keep[sl].sum() == wanted
            pick = np.argsort(a[sl].flat[ids], kind="stable")[:wanted]
            direct[sl].flat[ids[pick]] = True
    assert row["reader"] == (labels[direct] == 2).sum()
    assert row["argus_local"] == (labels[keep_blanks(pool, b)] == 2).sum()
    assert row["dual"] == (labels[keep] == 2).sum()
    assert row["fixes"] == (labels[direct & ~keep] == 2).sum()
    assert row["introduced"] == (labels[keep & ~direct] == 2).sum()


def test_pooled_gain_cannot_hide_a_reversal_or_a_stronger_simple_control():
    macro = dict.fromkeys(
        (
            "reader",
            "argus",
            "blend",
            "reader_local",
            "argus_local",
            "raw_ranks",
            "shuffled",
            "uniform_expected",
        ),
        0.1,
    )
    macro["dual"] = 0.08
    assert decision({"a": macro}, macro)["advance"]
    assert not decision({"b": dict(macro, reader=0.07)}, macro)["advance"]
    assert not decision({"a": macro}, dict(macro, argus_local=0.07))["advance"]
