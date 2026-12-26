"""An ideal spiral: every patch must get its winding, the one that jumps must go, and rays must count right."""

import csv
import json
import sys

import numpy as np
import pytest
import tifffile

import link_windings

PITCH, AXIS = 15.0, 500.0  # sheets 15 voxels apart round x = y = 500


def sheet(winding, angle, z):
    """Points z y x on one winding. Its index steps by one where the angle jumps from pi to -pi."""
    index = winding + np.floor((angle + np.pi) / (2 * np.pi))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    radius = PITCH * (index + angle / (2 * np.pi))
    return np.stack(
        [z, AXIS + radius * np.sin(angle), AXIS + radius * np.cos(angle)], -1
    ), index


def write_patch(folder, grid):
    folder.mkdir(parents=True)
    for i, c in enumerate("zyx"):
        tifffile.imwrite(folder / f"{c}.tif", grid[..., i].astype("f4"))
    (folder / "meta.json").write_text("{}")


def test_patches_get_their_winding_and_rays_count_right(tmp_path, monkeypatch, capsys):
    solved, patches, out = (
        tmp_path / name for name in ("windings", "my traces", "linked")
    )
    solved.mkdir()
    angle, z = np.meshgrid(np.arange(-np.pi, np.pi, 0.01), np.arange(0, 100, 2.0))
    points, index = zip(*(sheet(w, angle, z) for w in range(5, 16)))
    zyx = np.rint(np.concatenate([p.reshape(-1, 3) for p in points])).astype("<i4")
    np.savez(solved / "band_0_100.npz", zyx=zyx)
    np.savez(
        solved / "wind.npz", wind=np.concatenate([i.ravel() for i in index]), sense=1
    )
    points = [{"x": AXIS, "y": AXIS, "z": h} for h in (0, 100)]
    (tmp_path / "axis.json").write_text(json.dumps({"control_points": points}))

    truth = {}
    for w in range(6, 14):
        for n, middle in enumerate(
            (-2.0, 0.5, np.pi)
        ):  # the last one lies across the step
            angle, z = np.meshgrid(
                middle + np.linspace(-0.4, 0.4, 16), np.linspace(5, 95, 16)
            )
            truth[f"w{w:02d}_{n}"] = w
            write_patch(patches / f"w{w:02d}_{n}", sheet(w, angle, z)[0])
    angle, z = np.meshgrid(np.linspace(0.6, 1.4, 16), np.linspace(5, 95, 16))
    jump = np.where((z < 50)[..., None], sheet(8, angle, z)[0], sheet(9, angle, z)[0])
    write_patch(patches / "jump", jump)
    write_patch(patches / "lost", sheet(40, angle, z)[0])  # no tracks out there

    monkeypatch.setattr(
        sys,
        "argv",
        ["link_windings.py", str(tmp_path), "--patches", str(patches), "--rays", "400"],
    )
    link_windings.main()
    assert "24 of 26 patches lie on one winding" in capsys.readouterr().out

    with open(out / "patches.csv", newline="") as f:
        rows = {r["patch"]: r for r in csv.DictReader(f)}
    assert (
        b"\r" not in (out / "patches.csv").read_bytes()
    )  # so that awk and cut can read it
    assert rows["jump"]["used"] == "0" and float(rows["jump"]["agree"]) < 0.6
    assert rows["lost"]["used"] == rows["lost"]["seen"] == "0"
    assert rows["jump"]["seen"] == rows["lost"]["vertices"] == "256"
    assert (
        not (out / "patches/jump").exists()
        and len(list((out / "patches").iterdir())) == 24
    )
    # A patch across the step may be counted from either side of it.
    assert all(
        int(rows[p]["winding"]) in ((w,) if p[-1] != "2" else (w, w + 1))
        for p, w in truth.items()
    )

    collections = json.loads((out / "drawn_control_points.json").read_text())[
        "collections"
    ]
    assert len(collections) > 50
    for ray in collections.values():
        x, y, winding = np.array(
            [(*p["p"][:2], p["wind_a"]) for p in ray["points"].values()]
        ).T
        steps = (
            np.hypot(x - AXIS, y - AXIS) - np.hypot(x[0] - AXIS, y[0] - AXIS)
        ) / PITCH
        assert np.array_equal(np.rint(steps), winding - winding[0])


@pytest.mark.parametrize("kept", [(0.94, 0.91), (0.91, 0.94)])
def test_count_goes_the_way_that_breaks_fewer_votes(tmp_path, monkeypatch, kept):
    store = tmp_path / "tracks.dbm.vctracks"
    store.mkdir()
    # Slices 4000 to 5150 were asked for, but the scroll's tracks begin at 5000.
    (store / "metadata.json").write_text('{"z": [4000, 5150]}')
    np.array([[5000, 5040], [5020, 5148]], "<i4").tofile(store / "z_bounds.i32")
    calls = []

    def lattice(tool, store, *args, **how):
        calls.append((tool, args))
        if tool == "lattice-centre":
            return "start point (x y z): 300.0 400.0 5080"
        folder = args[3]
        folder.mkdir()
        way = args[args.index("--sense") + 1]
        return (
            f"vote weight kept 0.9900, 0 s\nvote weight kept {kept[way < 0]:.4f}, 1 s"
        )

    monkeypatch.setattr(link_windings, "lattice", lattice)
    link_windings.count(tmp_path, tmp_path / "axis.json", 0)

    *trials, march, last = calls[1:]
    assert [t[1][1:3] for t in trials] == [(5000, 5150)] * 2  # not outside the slices
    right = 1 if kept[0] > kept[1] else -1
    assert march[0] == "lattice-march" and last[0] == "lattice-unroll"
    assert all(c[1][c[1].index("--sense") + 1] == right for c in (march, last))
    axis = json.loads((tmp_path / "axis.json").read_text())
    assert axis["control_points"] == [{"x": 300.0, "y": 400.0, "z": 5080}]
    assert not (tmp_path / "trial").exists()
