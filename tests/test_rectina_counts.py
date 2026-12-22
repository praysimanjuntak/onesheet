import numpy as np
import pytest

from rectina_counts import at_recall, counts, curve, transfer
from share import marked, shares


def test_share_never_splits_ties_or_learns_from_the_held_out_scroll():
    population = np.zeros(65536, "i8")
    population[[9, 5, 0]] = 2, 6, 2
    top = marked(population)
    assert (
        top.searchsorted(0.5, side="right") - 1 == 65536 - 6
    )  # stop above the tie at 5
    views = {"a": "A", "b": "B", "c": "C"}

    def learn(blank_bin):
        hist = np.zeros((2, 65536), "u4")
        hist[1, 60000], hist[0, 100], hist[0, 50000] = 20, 60, 20
        curves = {s: curve(hist) for s in views}
        own = hist.copy()
        own[0, 50000], own[0, blank_bin] = 0, own[0, blank_bin] + 20
        curves["a"] = curve(own)
        totals = {s: hist.sum(0) for s in views} | {"a": own.sum(0)}
        return next(r for r in shares(curves, totals, views, 0.04) if r["sid"] == "a")

    # Moving the held-out view's own blanks changes its error, not the share it was given.
    low, high = learn(100), learn(65000)
    assert low["share"] == high["share"] and low["fpr"] == 0
    assert high["fpr"] > 0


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
