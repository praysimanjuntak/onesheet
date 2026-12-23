import json

import numpy as np
import tifffile

import clean_mesh
import fit_pool
from fit_pieces import clean
from piece_io import read_grid, write_pieces


def sheet(height):
    """A flat 40 x 60 mesh lifted by `height`, on sheets 13 voxels apart."""
    y, x = np.mgrid[0:40, 0:60] * 20.0
    xyz = np.stack((x, y, np.zeros_like(x) + height), 2)
    return xyz, np.zeros_like(xyz) + (0, 0, 1), np.full(x.shape, 1 / 13)


def climb(steps):
    return np.tile(np.interp(np.arange(60), (29, 29 + steps), (0, 13)), (40, 1))


def apart(labels):
    """Both sides are kept, and no piece has a foot on each."""
    before, after = set(np.unique(labels[:, :29])), set(np.unique(labels[:, 34:]))
    return bool(before - {0} and after - {0} and not before & after - {0})


def test_a_jump_to_the_next_sheet_is_cut_along_rows_and_columns():
    xyz, up, rho = sheet(climb(1))
    assert apart(clean(xyz, up, rho))
    assert apart(clean(xyz.swapaxes(0, 1), up.swapaxes(0, 1), rho.T).T)


def test_one_strong_spot_opens_a_gradual_seam_and_none_leaves_it_whole():
    gradual = climb(3)
    assert not apart(clean(*sheet(gradual)))
    gradual[17:22] = climb(1)[17:22]
    assert apart(clean(*sheet(gradual)))


def test_a_flat_sheet_stays_whole_and_unknown_normals_keep_nothing():
    xyz, up, rho = sheet(0)
    labels = clean(xyz, up, rho)
    assert (labels[1:-1, 1:-1] == 1).all() and not labels[0].any()
    assert not clean(xyz, up * np.nan, rho).any()


def test_a_window_gets_the_pieces_that_reach_it_with_their_own_vertices(tmp_path):
    labels = np.zeros((10, 20), np.uint8)
    labels[1:9, 1:9], labels[1:9, 11:19] = 1, 2
    xyz = np.random.default_rng(0).uniform(1, 90, (10, 20, 3)).astype("f4")
    xyz[..., 2] = np.where(labels == 1, 100, 349.7)
    np.savez(tmp_path / "labels-000.npz", **{"m": labels, "m/xyz": xyz[labels > 0]})
    row = {"name": "m", "z": [100, 350]}
    (tmp_path / "labels-000.jsonl").write_text(json.dumps(row) + "\n")
    fit_pool.main(tmp_path, 349, 350, tmp_path / "out")
    [piece] = (tmp_path / "out").iterdir()
    assert (read_grid(piece) == xyz[1:9, 11:19]).all()


def test_a_trace_from_the_other_scan_is_moved_for_the_cut_and_comes_back_in_place(
    tmp_path,
):
    scan, folder = "20250728140407", tmp_path / "trace"
    move = clean_mesh.OTHER[scan]
    fine = np.random.default_rng(0).uniform(8e3, 18e3, (6, 7, 3))
    trace = (fine @ move[:, :3].T + move[:, 3]).astype("f4")
    folder.mkdir()
    for axis, plane in zip("xyz", np.moveaxis(trace, 2, 0)):
        tifffile.imwrite(folder / f"{axis}.tif", plane)
    about = {"scale": [0.04878, 0.04878], "volume": scan}
    (folder / "meta.json").write_text(json.dumps({"format": "tifxyz", **about}))
    own = {}
    name, moved = clean_mesh.mesh(str(folder), "PHerc0139", own)
    np.testing.assert_allclose(moved * 4, fine, atol=0.01)
    source, meta = own[name]
    write_pieces(tmp_path / "out", name, source, np.ones((6, 7), int), **meta)
    [piece] = (tmp_path / "out").iterdir()
    meta = json.loads((piece / "meta.json").read_text())
    assert about.items() <= meta.items()
    assert abs(meta["area_vx2"] - 30 / 0.04878**2) < 1  # in the voxels of its own scan
    assert abs(meta["area_cm2"] - 30 * 0.0192**2) < 1e-9
    assert (tifffile.imread(piece / "y.tif") == trace[..., 1]).all()
