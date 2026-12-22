import numpy as np

from piece_turns import angles, pair_mass, unwrap


def test_angular_branch_cut_is_not_a_sheet_change():
    t = np.linspace(-1.65, 1.3, 36)
    z = np.arange(4)[:, None] * 20 + 100
    r = 120 + t * 12
    x, y, z = np.broadcast_arrays(
        500 + r * np.cos(t * 2 * np.pi), 700 + r * np.sin(t * 2 * np.pi), z
    )
    grid = np.stack([x, y, z], -1)
    _, lift = angles(
        grid, np.ones((3, 35), bool), np.array([[500, 700, 50], [500, 700, 200]])
    )
    np.testing.assert_allclose(np.diff(lift, axis=1), np.diff(t)[0], atol=2e-5)
    assert lift[0, -1] - lift[0, 0] > 2.8


def test_loop_around_axis_cannot_be_given_a_single_lift():
    y, x = np.mgrid[-3:4, -3:4]
    phase = (np.arctan2(y, x) / (2 * np.pi)) % 1
    assert unwrap(phase, np.maximum(abs(y), abs(x)) >= 2) is None


def test_cross_turn_mass_differentiates_cutting_and_deleting():
    turns = np.array([-1, -1, -1, 0])
    raw = pair_mass(np.ones(4, dtype=int), turns)
    assert raw["minority"] == 1 and raw["bad_joined"] == 1.5
    split = pair_mass(np.array([1, 1, 1, 2]), turns)
    assert split["bad_joined"] == 0 and split["bad_both_kept"] == raw["bad_joined"]
    assert split["same_joined"] == raw["same_joined"]
    lost = pair_mass(np.array([1, 1, 1, 0]), turns)
    assert lost["bad_both_kept"] == 0 and lost["same_joined"] < split["same_joined"]
    assert pair_mass(np.zeros(4, int), turns)["retained"] == 0
