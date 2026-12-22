import numpy as np

from piece_witness import Band, witness


def _chart(rows, cols, z=1000.0):
    """Reviewed chart at 20-voxel pitch: UV (r, c) sits at x=1000+20c, y=1000+20r."""
    i, j = np.mgrid[:rows, :cols]
    xyz = np.stack((1000 + 20.0 * j, 1000 + 20.0 * i, np.full(i.shape, z)), -1)
    return xyz.astype("f4")


def _turns(z):
    """Two turns over one footprint, side by side in one chart, 41 columns apart."""
    gap = np.full((5, 1, 3), -1, "f4")
    return np.concatenate([_chart(5, 40), gap, _chart(5, 40, z)], 1)


def _strip(n, row, pitch=20.0):
    """1 x n mesh strip on the first turn along chart `row`, from chart column 5."""
    c = np.arange(n)
    xyz = (1100 + pitch * c, np.full(n, 1000.0 + 20 * row), np.full(n, 1000.0))
    return np.stack(xyz, -1)[None]


def _found(out):
    a, b, bad = out
    lo, hi = np.minimum(a, b).tolist(), np.maximum(a, b).tolist()
    return sorted(zip(lo, hi, bad.tolist()))


def test_band_inverts_a_flat_chart_across_query_batches():
    band = Band(_chart(30, 40))
    u, v = np.meshgrid(np.linspace(0, 29, 70), np.linspace(0, 39, 80), indexing="ij")
    uv = np.column_stack((u.ravel(), v.ravel()))  # 5600 queries: over one batch
    x, y = 1000 + 20 * uv[:, 1], 1000 + 20 * uv[:, 0]
    pts = np.column_stack((x, y, np.full(len(uv), 1003.0)))  # 3 voxels off the sheet
    np.testing.assert_allclose(band.project(pts), uv, atol=1e-4)
    assert np.isnan(band.project(pts[::1000] + [0, 0, 2])).all()  # 5 voxels off


def test_band_abstains_when_another_turn_is_within_reach():
    pts = np.array([[1100, 1040, 1003], [1100, 1040, 1001]], float)
    uv = Band(_turns(1006)).project(pts)
    assert np.isnan(uv[0]).all()  # 3 voxels from both turns, 41 columns apart
    np.testing.assert_allclose(uv[1], [2, 5], atol=1e-4)  # 5 voxels from the second


def test_witness_flags_a_strip_stepping_onto_another_turn_along_rows_and_columns():
    xyz = np.concatenate([_strip(24, 2), _strip(24, 3)])
    xyz[0, 12:, 2] = 1030  # the first strip continues on the next turn
    base = np.ones(xyz.shape[:2], bool)
    band = Band(_turns(1030))
    # Starts 4-11 span the step (49 cells); at starts 3 and 12 it splits an end pair.
    want = [(0, c, 4 <= c <= 11) for c in (1, 2, *range(4, 12), 13, 14)]
    want += [(1, c, False) for c in range(1, 15)]
    rows = sorted((24 * r + c, 24 * r + c + 8, bad) for r, c, bad in want)
    cols = sorted((2 * c + r, 2 * c + 16 + r, bad) for r, c, bad in want)
    assert _found(witness(band, xyz, base)) == rows
    assert _found(witness(band, xyz.transpose(1, 0, 2), base.T)) == cols


def test_witness_needs_an_unbroken_strip_with_charted_ends():
    chart = _chart(5, 40)
    chart[2, 5] = -1  # reference hole under strip vertex 0
    xyz = _strip(24, 2)
    xyz[0, 12] = np.nan  # mesh hole
    base = np.isfinite(xyz).all(-1)
    assert _found(witness(Band(chart), xyz, base)) == [(2, 10, False), (14, 22, False)]


def test_witness_abstains_between_thresholds_and_away_from_the_band():
    xyz = np.concatenate([_strip(11, 1), _strip(11, 3, pitch=50)])  # 8 vs 20 cells
    base = np.ones(xyz.shape[:2], bool)
    band = Band(_chart(5, 40))
    assert _found(witness(band, xyz, base)) == [(1, 9, False)]
    a, b, bad = witness(band, xyz + [0, 0, 4000], base)
    flat = xyz.reshape(-1, 3)
    assert flat[a].shape == flat[b].shape == (0, 3)
    assert bad.dtype == bool and not bad.size
