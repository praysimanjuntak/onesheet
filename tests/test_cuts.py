import numpy as np
import pytest
import tifffile

from piece_io import patch
from slip_score import section
from sources import digest


def test_source_patch_keeps_native_frame_and_rejects_silent_grid_change(tmp_path):
    i, j = np.mgrid[:3, :5]
    for name, plane in zip("xyz", (100 + j, 200 + i, 300 + 2 * i + j)):
        tifffile.imwrite(tmp_path / (name + ".tif"), plane.astype("f4"))
    mask = np.ones((6, 10), "u1")
    mask[2, 4] = 0
    tifffile.imwrite(tmp_path / "mask.tif", mask)
    pins = {p.name: digest(p) for p in tmp_path.iterdir()}
    g = patch(tmp_path, "test", pins)
    assert np.isnan(g[1, 2]).all()
    assert g[2, 4].tolist() == [104, 202, 308]
    tifffile.imwrite(tmp_path / "x.tif", (101 + j).astype("f4"))
    with pytest.raises(ValueError, match="checksum"):
        patch(tmp_path, "test", pins)


def test_nearby_cut_does_not_count_as_severing_the_annotated_transition():
    row, col = np.zeros((4, 5)), np.zeros((3, 6))
    row[0, 1] = 24
    col[2, 1] = 21
    assert not section((row, col), [0, 2], [0, 4]).any()
    assert section((row, col), [3, 1], [1, 1]).tolist() == [0, 21]
