import numpy as np
import pytest

from piece_panel import section_axes


@pytest.mark.parametrize("transpose", [False, True])
def test_section_follows_the_chord_across_depth_without_flattening_the_sheet(transpose):
    r, c = np.mgrid[:4, :11]
    xyz = np.stack((1000.0 + r * 20, 3000.0 + c * 12, 500.0 + c * 16), axis=-1)
    if transpose:
        xyz = xyz.transpose(1, 0, 2)
        a, b = 5, 37
    else:
        a, b = 12, 20
    axes = section_axes(xyz, a, b)
    ends = xyz.reshape(-1, 3)[[a, b]]
    local = (ends - ends.mean(0)) @ axes.T
    np.testing.assert_allclose(local, [[-80, 0, 0], [80, 0, 0]], atol=1e-10)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(axes[1], [0, 0.8, -0.6], atol=1e-10)
