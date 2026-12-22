import numpy as np

from piece_witness import Band


def test_bilinear_chart_abstains_on_second_turn():
    i, j = np.mgrid[0:3, 0:4]
    surface = np.stack([10 + i * 20, 20 + j * 20, 40 + i * j], axis=2).astype(float)
    pts = np.array([[20, 25, 40.125], [20, 25, 50]], float)
    uv = Band(surface).project(pts)
    np.testing.assert_allclose(uv[0], [0.5, 0.25], atol=1e-6)
    assert np.isnan(uv[1]).all()
    adjacent = np.concatenate(
        [surface, np.full_like(surface, -1), surface + [0, 0, 3]], axis=1
    )
    assert np.isnan(Band(adjacent).project(pts)[0]).all()
