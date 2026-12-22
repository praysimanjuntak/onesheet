import numpy as np
import pytest

from strokes import cut, document, trace


def test_trace_does_not_jump_an_unsupervised_hole():
    mask = np.ones((8, 9), bool)
    mask[1:, 3:6] = False
    route = trace(mask)
    assert mask[tuple(route.T)].all()
    assert np.max(abs(np.diff(route, axis=0))) == 1
    assert route[:, 0].min() == 0
    assert route[:, 1].min() < 3 and route[:, 1].max() >= 6


def test_no_join_across_cut_or_between_components():
    xyz = np.column_stack((np.arange(12), np.zeros((12, 2)))) * 19.0
    paths = [("left", xyz[:8]), ("right", xyz[8:])]
    ok = np.ones(10, bool)
    ok[3] = False
    doc = document(cut(paths, ok))
    cols = list(doc["collections"].values())
    assert [list(c["points"]) for c in cols] == [
        [str(j) for j in range(k, k + 4)] for k in [0, 4, 8]
    ]
    assert cols[1]["points"]["4"]["p"] == [76, 0, 0]
    assert all(p["wind_a"] is None for c in cols for p in c["points"].values())
    ok[-2] = False
    assert len(cut(paths, ok)) == 2
    with pytest.raises(ValueError):
        cut(paths, ok[:-1])
