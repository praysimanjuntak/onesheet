import numpy as np
import pytest

from rectina_counts import at_recall, counts, curve, transfer


def test_tied_blanks_are_not_split_by_the_recall_target():
    y = np.array([2, 2, 1, 1, 2, 1, 1], "u1")
    p = np.array([0.99, 0.7, 0.700001, 0.699999, 0.1, 0.11, 0], "f4")
    # Use the exact center of one uint16 bin for all three near-equal scores.
    p[1:4] = 45000 / 65535 + np.array([0, 1e-6, -1e-6])
    hist = counts(y, p)
    rounded = np.rint(p.astype("f8") * 65535).astype("u2")
    np.testing.assert_array_equal(counts(y, rounded), hist)
    assert at_recall(hist, 1 / 3) == 0
    assert at_recall(hist, 0.5) == 0.5
    assert at_recall(hist, 1) == 0.75
    for target in (0, 1.01, np.nan):
        with pytest.raises(ValueError, match="recall"):
            at_recall(hist, target)


def test_frozen_threshold_excludes_the_whole_test_scroll_and_keeps_ties():
    # One high-scoring negative on B; none on C. At 1/8 their mean admits it.
    a = curve(np.array([[0, 0, 4], [0, 1, 1]]))
    b = curve(np.array([[2, 1, 1], [0, 1, 1]]))
    c = curve(np.array([[4, 0, 0], [0, 1, 1]]))
    curves = {"a1": a, "a2": a, "b": b, "c": c}
    rows = list(transfer(curves, {s: s[0] for s in curves}, 0.125))
    for r in rows[:2]:
        assert r["local_recall"] == 0
        assert r["other_scrolls_threshold_u16"] == 2
        assert r["transfer_fpr"] == 1 and r["transfer_recall"] == 0.5
    assert rows[2]["transfer_fpr"] == 0
