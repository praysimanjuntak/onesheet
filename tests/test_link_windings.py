"""An ideal spiral: every patch must get its winding, the one that jumps must go, and rays must count right."""

import csv
import json
import shutil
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


def counted(folder, middle=AXIS):
    """A folder with a finished count of windings 5 to 15, and the axis it was counted about."""
    solved = folder / "windings"
    solved.mkdir(parents=True)
    angle, z = np.meshgrid(np.arange(-np.pi, np.pi, 0.01), np.arange(0, 100, 2.0))
    points, index = zip(*(sheet(w, angle, z) for w in range(5, 16)))
    zyx = np.rint(np.concatenate([p.reshape(-1, 3) for p in points])).astype("<i4")
    np.savez(solved / "band_0_100.npz", zyx=zyx)
    wind = np.concatenate([i.ravel() for i in index])
    np.savez(solved / "wind.npz", wind=wind, sense=1)
    return write_axis(folder / "axis.json", middle)


def write_axis(path, middle, **more):
    points = [{"x": middle, "y": middle, "z": h} | more for h in (0, 100)]
    path.write_text(json.dumps({"control_points": points}))
    return path


def link(monkeypatch, folder, *more):
    command = ["link_windings.py", str(folder), "--rays", "400", *map(str, more)]
    monkeypatch.setattr(sys, "argv", command)
    link_windings.main()


def part(winding, turns=0.12, middle=0.5, rows=16, columns=16):
    """A patch on one winding, `turns` of a turn wide."""
    half = np.pi * turns
    angle, z = np.meshgrid(
        middle + np.linspace(-half, half, columns), np.linspace(5, 95, rows)
    )
    return sheet(winding, angle, z)[0]


def test_a_second_run_keeps_its_middle_line_and_refuses_another(tmp_path, monkeypatch):
    found, given = counted(tmp_path), write_axis(tmp_path / "given.json", AXIS)
    for w in range(6, 14):
        write_patch(tmp_path / f"patches/w{w}", part(w))
    (tmp_path / "windings/axis.json").write_bytes(given.read_bytes())
    link(monkeypatch, tmp_path, "--axis", given)
    first = (tmp_path / "linked/patches.csv").read_text()

    # Without --axis it still counts from the line of the first run, not from the one that lies about.
    write_axis(found, AXIS + 100)
    shutil.rmtree(tmp_path / "linked")
    link(monkeypatch, tmp_path)
    assert (tmp_path / "linked/patches.csv").read_text() == first

    shutil.rmtree(tmp_path / "linked")
    other = write_axis(tmp_path / "other.json", AXIS + 5)
    for wrong in (["--axis", other], ["--sense", "-1"]):
        with pytest.raises(SystemExit, match="Delete it to count again"):
            link(monkeypatch, tmp_path, *wrong)
    # A count of an older version does not say what line it was given.
    (tmp_path / "windings/axis.json").unlink()
    with pytest.raises(SystemExit, match="Delete it to count again"):
        link(monkeypatch, tmp_path, "--axis", given)
    assert not (tmp_path / "linked").exists()


def test_a_middle_line_in_other_voxels_is_refused(tmp_path):
    store = tmp_path / "tracks.dbm.vctracks"
    store.mkdir()
    (store / "metadata.json").write_text('{"z": [0, 100]}')
    np.array([[0, 90], [5, 95]], "<i4").tofile(store / "z_bounds.i32")
    points = np.concatenate([part(w, 0.9).reshape(-1, 3) for w in range(5, 16)])
    np.rint(points).astype("<i4").tofile(store / "coordinates.i32")
    with pytest.raises(SystemExit, match="x 2000, y 2000.*Is it in their voxels"):
        link_windings.count(tmp_path, write_axis(tmp_path / "a.json", 4 * AXIS), 1)
    short = json.dumps({"control_points": [{"x": AXIS, "y": AXIS, "z": 400}]})
    (tmp_path / "b.json").write_text(short)
    with pytest.raises(SystemExit, match="covers z 400 to 400"):
        link_windings.count(tmp_path, tmp_path / "b.json", 1)


def test_a_tie_and_a_missed_middle_are_said_aloud(tmp_path, monkeypatch, capsys):
    def lattice(tool, store, *args, **how):
        args[3].mkdir()
        return "vote weight kept 0.9324, 1 s"

    monkeypatch.setattr(link_windings, "lattice", lattice)
    link_windings.direction(tmp_path, tmp_path / "axis.json", [0, 100], tmp_path / "t")
    assert "a tie, so the direction is a guess" in capsys.readouterr().out

    axis = counted(tmp_path)
    for w in range(6, 14):
        write_patch(tmp_path / f"patches/w{w}", part(w))
    for radius, told in ((150, False), (940, True)):
        write_axis(axis, AXIS, radius=radius)
        link(monkeypatch, tmp_path)
        said = "The middle of the scroll was found nowhere near z 0, 100"
        assert (said in capsys.readouterr().out) == told
        shutil.rmtree(tmp_path / "linked")
    points = {"control_points": [{"x": AXIS, "y": AXIS, "z": 50}]}
    axis.write_text(json.dumps(points))
    assert "at one height only, z 50" in link_windings.missed(axis)


@pytest.mark.parametrize("sense", [1, -1])
def test_a_hole_in_a_finished_winding_does_not_shift_its_numbers(tmp_path, sense):
    """Four turns, one of them with a hole over 60% of it, once in the middle and once at its beginning."""
    turn = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    for w in range(6, 10):
        angle, z = np.meshgrid(turn, np.arange(0, 100, 20.0))
        radius = PITCH * (w + angle / (2 * np.pi))
        x = AXIS + radius * np.cos(sense * angle)
        y = AXIS + radius * np.sin(sense * angle)
        grid = np.stack([z, y, x], -1)
        if w == 7:
            grid[:, 36:144] = -1
        if w == 8:
            grid[:, :108] = -1
        write_patch(tmp_path / f"w{w:03d}", grid)
    axis = link_windings.Axis(write_axis(tmp_path / "axis.json", AXIS))
    points, number, way = link_windings.finished(tmp_path, axis, 0, 100)
    assert way == sense
    # A sheet further out by one pitch is one winding on, wherever it is looked at.
    angle, radius = axis.polar(points)
    along = (sense * angle) % (2 * np.pi)
    index = np.rint(radius / PITCH - along / (2 * np.pi))
    # The index steps where the angle jumps, half a turn on.
    before, after = along < np.pi - 0.01, along > np.pi + 0.01
    assert set(number[before] - index[before]) == {0}
    assert set(number[after] - index[after]) == {1}


def test_windings_that_are_not_whole_turns_are_refused(tmp_path):
    """Three sheets of a third of a turn each, one behind the other, as if they were three turns."""
    for w in range(3):
        angle, z = np.meshgrid(np.linspace(0, 2, 60) + 2 * w, np.arange(0, 100, 20.0))
        x, y = AXIS + 300 * np.cos(angle), AXIS + 300 * np.sin(angle)
        write_patch(tmp_path / f"w{w + 1:03d}", np.stack([z, y, x], -1))
    axis = link_windings.Axis(write_axis(tmp_path / "axis.json", AXIS))
    with pytest.raises(SystemExit, match="not whole turns"):
        link_windings.finished(tmp_path, axis, 0, 100)


def test_masked_vertices_do_not_count(tmp_path, monkeypatch):
    counted(tmp_path)
    for w in range(6, 14):
        write_patch(tmp_path / f"patches/w{w}", part(w))
    grid = part(8, rows=40, columns=40)
    grid[20:] = part(9, rows=40, columns=40)[20:]
    mask = np.full((80, 80), 255, "u1")
    mask[40:] = 0  # two samples a vertex
    write_patch(tmp_path / "patches/masked", grid)
    tifffile.imwrite(tmp_path / "patches/masked/mask.tif", mask)
    link(monkeypatch, tmp_path)
    with open(tmp_path / "linked/patches.csv", newline="") as f:
        rows = {r["patch"]: r for r in csv.DictReader(f)}
    assert rows["masked"]["used"] == "1" and rows["masked"]["vertices"] == "800"


def test_cut_keeps_long_and_jumping_traces_in_pieces(tmp_path, monkeypatch):
    counted(tmp_path)
    for w in range(6, 14):
        write_patch(tmp_path / f"patches/w{w}", part(w))
    about = json.dumps({"scale": [0.05, 0.05], "area_cm2": 2.0})
    jump = part(8, rows=40, columns=40)
    jump[20:] = part(9, rows=40, columns=40)[20:]
    mask = np.full((40, 40), 255, "u1")
    mask[:, :8] = 0
    # One trace on one sheet, but it goes round one and a half times.
    whole = part(8, turns=1.5, rows=40, columns=300)
    for name, grid in (("jump", jump), ("long", whole)):
        write_patch(tmp_path / "patches" / name, grid)
        (tmp_path / "patches" / name / "meta.json").write_text(about)
    tifffile.imwrite(tmp_path / "patches/jump/mask.tif", mask)
    link(monkeypatch, tmp_path)
    with open(tmp_path / "linked/patches.csv", newline="") as f:
        rows = {r["patch"]: r for r in csv.DictReader(f)}
    assert rows["jump"]["used"] == rows["long"]["used"] == "0"

    shutil.rmtree(tmp_path / "linked")
    link(monkeypatch, tmp_path, "--cut")
    with open(tmp_path / "linked/patches.csv", newline="") as f:
        rows = {r["patch"]: r for r in csv.DictReader(f)}
    made = tmp_path / "linked/patches"
    for name, least in (("jump", 2), ("long", 2)):
        pieces = [p for p in rows if p.startswith(f"{name}_cut")]
        assert len(pieces) >= least and all(rows[p]["used"] == "1" for p in pieces)
    kept = [tifffile.imread(p / "x.tif") for p in made.glob("jump_cut*")]
    assert sum((x > 0).sum() for x in kept) < 40 * 32  # nothing from under the mask
    assert not np.isin(jump[:, :8, 2].astype("f4"), np.concatenate([x.ravel() for x in kept])).all()


def test_nothing_to_link_is_an_error(tmp_path, monkeypatch):
    counted(tmp_path)
    for w in range(6, 14):  # in voxels a quarter as wide
        write_patch(tmp_path / f"patches/w{w}", 4 * part(w))
    with pytest.raises(SystemExit, match="in the same voxels"):
        link(monkeypatch, tmp_path)
    assert not (tmp_path / "linked").exists()
    shutil.rmtree(tmp_path / "patches")
    grid = part(8)
    grid[8:] = part(9)[8:]
    write_patch(tmp_path / "patches/jump", grid)
    with pytest.raises(SystemExit, match="Nothing to fit"):
        link(monkeypatch, tmp_path)
