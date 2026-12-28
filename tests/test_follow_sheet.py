"""Wavy sheets that touch each other in one place: the surface must stay on the sheet it started on."""

import json
import sys

import numpy as np
import pytest
import tifffile

import follow_sheet

SHAPE = np.array([500, 500, 380])


def wave(z, y):
    return 6 * np.sin(y / 45) + 4 * np.sin(z / 60)


def write_volume(root):
    """Level 1 of a small OME-Zarr. Sheets across x, 10 voxels thick and 8 apart, but pressed together around z 250, y 330."""
    z, y = np.mgrid[: SHAPE[0], : SHAPE[1]].astype("f4")
    apart = 8 * (1 - np.exp(-((z - 250) ** 2 + (y - 330) ** 2) / (2 * 35**2)))
    x = np.arange(SHAPE[2])
    ct = np.full(SHAPE, 40, "f4")
    for k in range(-9, 10):
        # The sheet with number 0 stays in place, the others move towards it.
        inner = 230 + wave(z, y) + k * (10 + apart)
        depth = x - inner[..., None]
        inside = (depth >= 0) & (depth < 10)
        ct[inside] = (150 - 50 * (np.abs(depth - 5) < 1))[inside]
    blocks = root / "ct-4.8um.zarr" / "1"
    blocks.mkdir(parents=True)
    about = {"shape": SHAPE.tolist(), "chunks": [128] * 3, "dtype": "|u1"}
    about |= {"compressor": None, "dimension_separator": "/"}
    (blocks / ".zarray").write_text(json.dumps(about))
    ct = np.pad(ct.astype("u1"), [(0, -n % 128) for n in SHAPE])
    for i, j, k in np.ndindex(*(np.array(ct.shape) // 128)):
        (blocks / f"{i}/{j}").mkdir(parents=True, exist_ok=True)
        part = ct[tuple(slice(128 * n, 128 * n + 128) for n in (i, j, k))]
        (blocks / f"{i}/{j}/{k}").write_bytes(part.tobytes())
    return blocks.parent


def test_the_surface_stays_on_its_sheet_and_tells_who_is_right(
    tmp_path, monkeypatch, capsys
):
    volume, out = write_volume(tmp_path), tmp_path / "out"
    monkeypatch.setattr(follow_sheet, "RUNS", ({}, {"outward": 2}))
    monkeypatch.setattr(follow_sheet, "RADII", (14, 22, 32, 46, 66, 94, 134))
    start = np.array([250, 250, 230 + wave(250, 250) + 3])  # 3 voxels into sheet 0
    # Beyond the contact one trace goes on along sheet 0, the other one along the next sheet.
    right = np.array([250, 345, 230 + wave(250, 345) + 3])
    wrong = right + (0, 0, 11)
    lines = ["place,mark,z,y,x"]
    for mark, point in (("P", start), ("one", wrong), ("other", right)):
        lines.append(",".join(["7", mark, *map(str, point * 2 + 0.5)]))
    (tmp_path / "places.csv").write_text("\n".join(lines) + "\n")
    arguments = ["follow_sheet.py", str(volume), str(out)]
    arguments += ["--places", str(tmp_path / "places.csv")]
    monkeypatch.setattr(sys, "argv", arguments)
    follow_sheet.main()
    folder = out / "place_7.tifxyz"
    grid = [tifffile.imread(folder / f"{c}.tif").astype(float) for c in "zyx"]
    z, y, x = ((c - 0.5) / 2 for c in grid)
    near = (follow_sheet.FAR <= 120) & (grid[0] > 0)
    assert near.sum() > 0.95 * (follow_sheet.FAR <= 120).sum()
    assert y[near].max() > 340  # it went through the contact
    assert np.abs(x - 230 - wave(z, y) - 3)[near].max() < 2.5
    assert json.loads((folder / "meta.json").read_text())["agreement"]["1 mm"] > 0.95
    assert "the six runs agree on" in capsys.readouterr().out
    assert (out / "answers.csv").read_text().split("\n")[1].startswith("7,other,")


def test_a_point_next_to_empty_ct_does_not_stop_the_tool(monkeypatch):
    monkeypatch.setattr(follow_sheet, "RADII", (14, 22, 32, 46))
    side = len(follow_sheet.CELLS)
    ct = np.zeros((side, side, 2 * follow_sheet.DEEP + 1), "f4")
    assert np.isfinite(follow_sheet.vote(ct)[0]).all()
    ct[: side // 2, :, 75:85] = 120  # papyrus on one side only
    assert np.isfinite(follow_sheet.vote(ct)[0]).all()


def test_a_packed_scan_reads_like_the_plain_one(tmp_path):
    """The open data's packed copies: blocks of 64 in files of 128, and behind them a table of where each lies."""
    vc_delta3d = pytest.importorskip("vc_delta3d")
    ct = np.random.default_rng(1).integers(1, 255, (128, 256, 192), "u1")
    ct[:64, :64, :64] = 0  # an empty block
    ct[:, 128:, 128:] = 0  # and a file that does not exist
    level = tmp_path / "ct-9.6um.vcd3d.zarr/0"
    codecs = [{"name": "bytes"}, {"name": "vc-delta3d"}]
    table = [{"name": "bytes"}, {"name": "crc32c"}]
    inside = {"chunk_shape": [64] * 3, "codecs": codecs, "index_codecs": table}
    about = {
        "shape": ct.shape,
        "data_type": "uint8",
        "chunk_grid": {"configuration": {"chunk_shape": [128] * 3}},
        "codecs": [{"configuration": inside | {"index_location": "end"}}],
    }
    level.mkdir(parents=True)
    (level / "zarr.json").write_text(json.dumps(about))
    padded = np.pad(ct, [(0, -n % 128) for n in ct.shape])
    for file in np.ndindex(1, 2, 2):
        body, places = b"", []
        for one in np.ndindex(2, 2, 2):
            low = 128 * np.array(file) + 64 * np.array(one)
            block = padded[tuple(slice(n, n + 64) for n in low)]
            if not block.any():
                places += [2**64 - 1] * 2
                continue
            data = vc_delta3d.compress(block.tobytes(), 64, 64, 64, 1)
            places += [len(body), len(data)]
            body += data
        if body:
            to = level / "c" / "/".join(map(str, file))
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(body + np.array(places, "<u8").tobytes() + b"\0" * 4)
    volume = follow_sheet.Volume(str(level.parent), 0)
    low, high = np.array([-5, 30, 20]), np.array([100, 250, 200])
    want = np.zeros(high - low, "f4")
    want[5:, :, :172] = ct[:100, 30:250, 20:]
    assert np.array_equal(volume.box(low, high), want)
    with pytest.raises(SystemExit, match="No scan that can be read"):
        follow_sheet.Volume(str(tmp_path), 0)


def test_a_point_outside_the_scan_stops_and_an_old_surface_is_named(
    tmp_path, monkeypatch, capsys
):
    volume, out = write_volume(tmp_path), tmp_path / "out"
    call = ["follow_sheet.py", str(volume), str(out)]
    monkeypatch.setattr(sys, "argv", [*call, "1000", "500", "4000"])
    with pytest.raises(SystemExit, match="the scan is empty there"):
        follow_sheet.main()
    assert not list(out.iterdir())
    (out / "x460_y500_z500.tifxyz").mkdir()
    monkeypatch.setattr(sys, "argv", [*call, "460", "500", "500"])
    follow_sheet.main()
    assert "is already there and was not made again" in capsys.readouterr().out
