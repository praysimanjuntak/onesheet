import json

import numpy as np
import pytest
import tifffile

from piece_io import read_grid, write_pieces

# IDs 3 and 7 touch; each bounding box also holds voids and vertices of the other ID.
LABELS = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 3, 3, 0, 7, 7, 7],
        [0, 0, 3, 3, 0, 7, 7, 7],
        [0, 0, 3, 3, 3, 3, 7, 7],
        [0, 0, 3, 3, 3, 3, 7, 7],
    ]
)


def _grid(h, w):
    """Exact in float32 and distinct per axis, so a moved or swapped point shows."""
    i, j = np.mgrid[:h, :w]
    return np.stack((1000.5 + 20 * j, 2000.25 + 20 * i, 3000.0 + 3 * i + 7 * j), -1)


def _tifxyz(folder, xyz, scale=0.05000000074505806):  # float32 0.05, as VC3D writes it
    folder.mkdir()
    for axis, plane in zip("xyz", np.moveaxis(xyz, -1, 0)):
        tifffile.imwrite(folder / f"{axis}.tif", plane.astype("f4"))
    meta = {"format": "tifxyz", "scale": [scale, scale]}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def _meta(folder):
    return json.loads((folder / "meta.json").read_text())


def test_read_grid_blanks_masked_and_sentinel_vertices_in_place(tmp_path):
    xyz = _grid(3, 5)
    xyz[0, 0] = -1
    folder = _tifxyz(tmp_path / "w", xyz)
    mask = np.full(
        (6, 10), 255, "u1"
    )  # twice the vertex grid: vertex (i, j) is (2i, 2j)
    mask[2, 4] = 0
    mask[5, 9] = 254  # partial block away from the sampled corner
    tifffile.imwrite(folder / "mask.tif", mask)
    want = xyz.copy()
    want[0, 0] = want[1, 2] = want[2, 4] = np.nan
    np.testing.assert_array_equal(read_grid(folder), want)


@pytest.mark.parametrize(
    ("scale", "extra", "image"),
    [
        (0.1, None, None),  # a 10-voxel grid would pass as 20-voxel pitch
        (0.05, "mask.tif", np.full((7, 10), 255, "u1")),  # no whole multiple of 3 x 5
        (0.05, "winding.tif", np.ones((3, 5), "f4")),  # the annotation would be lost
        (0.05, "overlapping.json", None),
    ],
)
def test_read_grid_refuses_folders_it_would_misread(tmp_path, scale, extra, image):
    folder = _tifxyz(tmp_path / "w", _grid(3, 5), scale)
    if extra == "overlapping.json":
        (folder / extra).write_text('{"overlapping":["another"]}')
    elif extra:
        tifffile.imwrite(folder / extra, image)
    with pytest.raises(ValueError):
        read_grid(folder)


def test_write_pieces_exports_touching_ids_apart_without_moving_points(tmp_path):
    xyz = _grid(5, 8)
    xyz[0] = np.nan  # unlabeled vertices may lack geometry
    assert write_pieces(tmp_path / "out", "w00", xyz, LABELS) == 2
    dirs = list((tmp_path / "out").iterdir())
    pieces = {_meta(p)["onesheet_id"]: p for p in dirs}
    assert len(dirs) == 2 and sorted(pieces) == [3, 7]
    assert all(p.name == f"piece_{key:06d}.tifxyz" for key, p in pieces.items())
    write_pieces(tmp_path / "again", "renamed", xyz, LABELS)
    ids = {_meta(p)["uuid"] for p in dirs}
    assert len(ids) == 2 and ids == {
        _meta(p)["uuid"] for p in (tmp_path / "again").iterdir()
    }
    for key, (r, c), (h, w), quads in [(3, (1, 2), (4, 4), 5), (7, (1, 5), (4, 3), 4)]:
        meta = _meta(pieces[key])
        assert meta["onesheet_origin_rc"] == [r, c]
        assert meta["spiral_patch_erode_cells"] == 0
        assert meta["area_vx2"] == pytest.approx(400 * quads)
        box = np.s_[r : r + h, c : c + w]
        own = LABELS[box][..., None] == key
        got = np.stack([tifffile.imread(pieces[key] / f"{a}.tif") for a in "xyz"], -1)
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, np.where(own, xyz[box], -1))
        coords = xyz[box][own[..., 0]]
        np.testing.assert_array_equal(meta["bbox"], [coords.min(0), coords.max(0)])
        np.testing.assert_array_equal(
            read_grid(pieces[key]), np.where(own, xyz[box], np.nan)
        )


def test_write_pieces_keeps_quads_meeting_at_a_corner_in_one_piece(tmp_path):
    labels = np.array([[4, 4, 0], [4, 4, 4], [0, 4, 4]])
    assert write_pieces(tmp_path / "out", "w00", _grid(3, 3), labels) == 1
    (piece,) = (tmp_path / "out").iterdir()
    assert _meta(piece)["area_vx2"] == pytest.approx(800)


@pytest.mark.parametrize(
    ("labels", "hole"),
    [
        # ID 2 quads meet only through a line of vertices: two surfaces, one ID.
        ([[1, 1, 0, 2, 2, 2, 2, 2], [1, 1, 0, 2, 2, 0, 2, 2]], None),
        # ID 2 is a line without a single quad: no surface at all.
        ([[1, 1, 0, 2, 2, 2, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]], None),
        # ID 2 names a vertex without geometry.
        ([[1, 1, 0, 2, 2, 2, 2, 2], [1, 1, 0, 2, 2, 2, 2, 2]], (1, 5)),
    ],
)
def test_write_pieces_refuses_an_id_that_is_not_one_surface(tmp_path, labels, hole):
    xyz = _grid(2, 8)
    if hole:
        xyz[hole] = np.nan
    with pytest.raises(ValueError):
        write_pieces(tmp_path / "out", "w00", xyz, np.array(labels))
    assert not any((tmp_path / "out").glob("*"))  # not even the valid ID 1


def test_write_pieces_writes_only_into_a_new_folder(tmp_path):
    xyz = _grid(5, 8)
    assert write_pieces(tmp_path / "none", "w00", xyz, np.zeros_like(LABELS)) == 0
    assert not any((tmp_path / "none").iterdir())
    old = tmp_path / "old"
    old.mkdir()
    (old / "keep.txt").write_text("earlier export")
    with pytest.raises((FileExistsError, ValueError)):
        write_pieces(old, "w00", xyz, LABELS)
    assert [p.name for p in old.iterdir()] == ["keep.txt"]
