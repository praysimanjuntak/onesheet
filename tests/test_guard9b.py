from types import SimpleNamespace

import numpy as np
import pytest

from guard9b import Guard, bounds_zyx, reserved_9b


def test_quad_interior_and_half_open_crop_edges():
    quads = np.array(
        [
            [[240, 720, 4000], [260, 720, 4000], [240, 740, 4020], [260, 740, 4020]],
            [[100, 300, 900.5], [200, 300, 900.5], [100, 400, 901], [200, 400, 901]],
        ]
    )
    guard = Guard(bounds_zyx(quads))
    # The crop misses all four vertices, including their individual 32-voxel guards.
    assert guard.intersects((900, 345, 145, 902, 355, 155))
    assert guard.intersects((868, 268, 68, 869, 269, 69))
    assert not guard.intersects((740, 300, 100, 868, 428, 228))
    assert not guard.intersects((934, 300, 100, 1062, 428, 228))
    assert not guard.intersects((900, 300, 233, 902, 400, 234))
    assert guard.intersects((4052, 720, 240, 4053, 730, 250))
    assert not guard.intersects((4053, 720, 240, 4054, 730, 250))


def test_never_apply_9b_geometry_in_another_frame():
    bbox = (0, 0, 0, 128, 128, 128)
    assert not reserved_9b(SimpleNamespace(name="PHerc0814"), bbox)
    for volume, level in [("other-scan", 0), ("20250521125136", 1)]:
        spec = SimpleNamespace(name="PHerc0009B", volume=volume, resolution=level)
        with pytest.raises(ValueError, match="level 0"):
            reserved_9b(spec, bbox)
