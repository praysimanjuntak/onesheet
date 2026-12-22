import numpy as np

from slip import alarms, confidence, pieces
from slip_field import decode
from union import merge, table


def test_overlap_counts_each_counted_event_once_and_keeps_alarm_order():
    assert merge({"p": [1]}, {"p": [2], "q": [3]}) == {"p": [1, 2], "q": [3]}
    event = {"patch": "p", "counted": True}
    ours = [
        event | {"event_index": i, "xyz": [i], "hit": h}
        for i, h in enumerate((1, 1, 0, 0))
    ]
    guard = [
        event | {"event_index": i, "xyz": [i], "hit": h}
        for i, h in enumerate((1, 0, 1, 0))
    ]
    ours.append(event | {"event_index": 4, "xyz": [4], "hit": 1, "counted": False})
    guard.append(ours[-1])
    kinds = {f"p|{i}": "gradual" for i in range(5)}
    assert table({"events": ours}, {"events": guard}, kinds) == {
        "gradual": [1, 1, 1, 1]
    }


def test_sheet_jump_cut_does_not_depend_on_grid_axis_or_normal_sign():
    y, x = np.mgrid[0:4, 0:14]
    xyz = np.stack((x * 18.0, y * 18.0, np.where(x >= 7, 14.0, 0.0)), axis=-1)
    n = np.zeros_like(xyz)
    n[:, :, 2] = np.where((x + y) % 2, 1, -1)
    horiz, vert = confidence(xyz, n)
    assert np.all(horiz[:, 6] == 14) and np.count_nonzero(horiz) == 4
    assert not vert.any()
    assert pieces(np.ones(14, bool), horiz[1] >= 10) == [slice(0, 7), slice(7, 14)]
    np.testing.assert_array_equal(
        confidence(xyz.transpose(1, 0, 2), n.transpose(1, 0, 2))[1], horiz.T
    )
    np.testing.assert_allclose(alarms(xyz, [horiz, vert], 10), [[117.0, 0.0, 7.0]])
    xyz[:, 7:] = np.nan
    assert not any(a.any() for a in confidence(xyz, n))


def test_no_jump_on_curved_surface_or_without_a_witness():
    y, t = np.mgrid[0:5, 0:12]
    n = np.stack([np.cos(t / 8), np.sin(t / 8), np.zeros_like(y)], axis=2)
    p = n * 160
    p[:, :, 2] = y * 18
    assert max(a.max() for a in confidence(p, n)) < 1e-4
    p[0, 6:] += n[0, 6:] * 14
    assert confidence(p, n)[0].max() < 1e-4
    assert pieces(np.array([1, 1, 0, 1, 1], bool), np.zeros(4, bool)) == [
        slice(0, 2),
        slice(3, 5),
    ]
    decoded = decode(np.array([[0, 0], [128, 128], [255, 128]], dtype=np.uint8))
    assert np.isnan(decoded[0]).all()
    np.testing.assert_allclose(decoded[1:], [[0, 0, 1], [1, 0, 0]])
