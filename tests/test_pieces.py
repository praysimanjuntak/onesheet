import numpy as np

from piece_natural import natural_pairs
from piece_score import outcomes, shifted
from pieces import (
    components,
    endpoints,
    footprint,
    quad_mask,
    restore,
    select,
    separate,
)
from split_mesh import screen


def test_screen_excludes_flagged_components_without_relaxing_to_unknown_support():
    grid = np.array([[1, 1, 2, 2, 0], [3, 3, 4, 4, 0]])
    flags = ["conflict", "development", "supported", "unresolved"]
    np.testing.assert_array_equal(
        screen(grid, flags), [[0, 0, 2, 2, 0], [3, 3, 4, 4, 0]]
    )
    np.testing.assert_array_equal(
        screen(grid, flags, True), [[0, 0, 0, 0, 0], [3, 3, 0, 0, 0]]
    )


def test_one_cut_does_not_stop_a_path_around_it_but_a_complete_wall_does():
    ok = np.ones((11, 18), bool)
    edges = np.zeros((11, 17))
    across = np.zeros((10, 18))
    edges[5, 8] = 17
    maps = edges, across
    core = select(ok, endpoints(maps), 6, 16)
    wall = restore(ok, maps, core, 16)
    assert wall[5, 3] == wall[5, 13] > 0 and not wall[5, 8] and not wall[5, 9]
    edges[:, 8] = 7
    edges[5, 8] = 17
    core = select(ok, endpoints(maps), 6, 16)
    wall = restore(ok, maps, core, 16)
    assert wall[5, 3] != wall[5, 13] and wall[5, 3] and wall[5, 13]
    assert quad_mask(wall).sum() == 160 and not quad_mask(wall)[:, 8].any()
    assert quad_mask(wall).sum() > quad_mask(core).sum()
    assert np.array_equal(wall.T, restore(ok.T, (across.T, edges.T), core.T, 16))


def test_a_seam_that_ends_inside_the_mesh_still_keeps_its_sides_apart():
    ok = np.ones((20, 24), bool)
    edges = np.zeros((20, 23))
    across = np.zeros((19, 24))
    # The score of one jump also spreads to the edges beside it; only the peak is the jump.
    edges[:8, 10:13] = 13, 20, 13
    piece = separate(ok, (edges, across), 12.82)
    assert (piece[:8, 9] > 0).all() and (piece[:8, 14] > 0).all()
    assert not np.isin(piece[:8, 9], piece[:8, 14]).any()
    assert not piece[:8, 11:13].any() and piece[12:].all()
    # Two edges are too short for a seam, and nothing else asks for a cut.
    edges[2:8] = 0
    assert (separate(ok, (edges, across), 12.82) == 1).all()


def test_full_fitter_footprint_erodes_once_and_preserves_a_corner_connection():
    xyz = np.ones((12, 24, 3))
    xyz[:, 11:14] = np.nan
    b = footprint(xyz)
    assert b[1:11, 1:10].all() and b.sum() == 90
    valid = np.zeros((9, 9), bool)
    valid[:5, :5] = True
    valid[4:, 4:] = True
    ids = components(valid)
    assert ids[0, 0] == ids[8, 8] == 1 and quad_mask(ids).sum() == 32


def test_unsupported_cores_cannot_reappear_and_deletion_is_not_repair():
    b = np.ones((8, 20), bool)
    ok = b.copy()
    ok[:, 9:11] = False
    edges = np.zeros((8, 19))
    across = np.zeros((7, 20))
    piece = restore(ok, (edges, across), components(ok), 16)
    assert not piece[:, 9:11].any()
    a = np.array([1, 1, 2])
    z = np.array([9, 14, 6])
    bad = np.array([True, True, False])
    obs = outcomes(piece, a, z, bad)
    assert (
        obs["bad_separated"] == 1 and obs["bad_joined"] == 0 and obs["good_joined"] == 1
    )
    assert 1 < shifted(b, piece, a, z, bad) < 2


def test_witness_flanks_do_not_wrap_or_cross_an_existing_hole():
    grid = np.ones((8, 20), bool)
    grid[4, 12] = False
    events = [
        {
            "transitions": [
                {"rc_a": [row, j], "rc_b": [row, j + 1]}
                for row, j in [(3, 2), (4, 9), (6, 9)]
            ]
        }
    ]
    a, b, bad = natural_pairs(grid, events, [])
    assert (a.tolist(), b.tolist(), bad.tolist()) == ([125], [134], [True])
