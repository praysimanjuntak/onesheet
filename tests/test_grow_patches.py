"""A fetched window must hold exactly the tracks inside it, with the crossings between them."""

import hashlib
import json
import sys

import numpy as np
import pytest

import grow_patches
from grow_patches import longest_first, window


@pytest.fixture
def published(tmp_path):
    """60 random tracks and 200 crossings in the format of Villa's public sets."""
    rng = np.random.default_rng(1)
    tracks = []
    for _ in range(60):
        start = rng.integers(100, 400, 3)
        tracks.append(
            start + np.cumsum(rng.integers(-1, 2, (rng.integers(5, 40), 3)), 0)
        )
    offsets = np.r_[0, np.cumsum([len(t) for t in tracks])]
    pairs = sorted(
        {tuple(sorted(rng.choice(60, 2, replace=False))) for _ in range(200)}
    )
    records = [
        (a, b, *(rng.integers(len(tracks[t])) for t in (a, b))) for a, b in pairs
    ]
    records = sorted(records + [(b, a, j, i) for a, b, i, j in records])
    own, partners, here, there = np.array(records).T
    along = [
        np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))] for t in tracks
    ]
    positions = np.array([along[t][i] for t, i in zip(own, here)])

    folder = tmp_path / "set.dbm.vctracks"
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({"track_count": 60}))
    np.concatenate(tracks).astype("<i4").tofile(folder / "coordinates.i32")
    offsets.astype("<i8").tofile(folder / "offsets.i64")
    (np.arange(60) % 2).astype("i1").tofile(folder / "family_codes.i8")
    np.array([(t[:, 0].min(), t[:, 0].max()) for t in tracks], "<i4").tofile(
        folder / "z_bounds.i32"
    )
    np.savez(
        tmp_path / "set.dbm.crossings.npz",
        offsets=np.searchsorted(own, np.arange(61)),
        partners=partners.astype("<i4"),
        self_local=here.astype("<i4"),
        partner_local=there.astype("<i4"),
        positions=positions,
    )
    return (
        str(tmp_path / "set.dbm"),
        tracks,
        set(zip(own, partners, here, there, positions)),
    )


def test_window_keeps_exactly_what_lies_inside(published, tmp_path):
    source, tracks, crossings = published
    out = tmp_path / "out"
    count = window(source, 200, 320, out)
    rows = [
        i for i, t in enumerate(tracks) if t[:, 0].min() >= 200 and t[:, 0].max() < 320
    ]
    assert 5 < len(rows) < 55 and count["track_count"] == len(rows)

    folder = out / "tracks.dbm.vctracks"
    offsets = np.fromfile(folder / "offsets.i64", "<i8")
    points = np.fromfile(folder / "coordinates.i32", "<i4").reshape(-1, 3)
    for i, row in enumerate(rows):
        assert np.array_equal(points[offsets[i] : offsets[i + 1]], tracks[row])
    assert np.array_equal(np.fromfile(folder / "source_ids.u64", "<u8"), rows)
    bounds = np.fromfile(folder / "z_bounds.i32", "<i4").reshape(-1, 2)
    assert bounds.tolist() == [
        [tracks[r][:, 0].min(), tracks[r][:, 0].max()] for r in rows
    ]
    assert np.array_equal(
        np.fromfile(folder / "family_codes.i8", "i1"), np.array(rows) % 2
    )

    with np.load(out / "tracks.dbm.crossings.npz") as npz:
        own = np.repeat(rows, np.diff(npz["offsets"]))
        names = "self_local", "partner_local", "positions"
        got = set(zip(own, np.array(rows)[npz["partners"]], *(npz[n] for n in names)))
    assert got == {c for c in crossings if c[0] in rows and c[1] in rows} and got


def test_window_without_tracks_says_where_they_are(published, tmp_path):
    with pytest.raises(SystemExit, match="only from z"):
        window(published[0], 9000, 9100, tmp_path / "out")


def test_too_few_slices_warn_first_and_fail_without_patches(
    published, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(grow_patches, "villa_grower", lambda out: lambda args: None)
    call = ["grow_patches.py", published[0], "200", "320", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", call)
    with pytest.raises(SystemExit, match="No patch"):
        grow_patches.main()
    assert capsys.readouterr().out.startswith("Take 900 slices or more")


def test_count_0_only_fetches_the_tracks(published, tmp_path, monkeypatch):
    out = tmp_path / "out"
    call = ["grow_patches.py", published[0], "200", "320", str(out), "--count", "0"]
    monkeypatch.setattr(sys, "argv", call)
    grow_patches.main()
    assert sorted(p.name for p in out.iterdir()) == [
        "tracks.dbm.crossings.npz",
        "tracks.dbm.vctracks",
    ]


def test_seeds_go_round_the_cubes_from_long_to_short():
    """Two cubes of 100 tracks each. The longest 5% are 7 of the first cube and 3 of the second."""

    class Tracks:
        arclengths = np.r_[np.arange(1000, 1100), np.arange(1000, 1100) - 3.5]
        offsets = np.arange(201)
        coordinates = np.repeat([[600, 0, 0], [0, 0, 0]], 100, axis=0)

    seeds, cutoff, count, chosen = longest_first(
        Tracks, excluded={199, 98}, random_seed=0
    )
    assert count == 200 and chosen == 10 and cutoff > 1092
    assert seeds.tolist() == [99, 198, 97, 197, 96, 95, 94, 93]


def test_a_second_run_skips_failed_starts_too(tmp_path, monkeypatch):
    fake = b"def previously_used_seed_rows(patches, tracks): return {1}\ndef main(argv): pass\n"
    (tmp_path / "grow_track_graph.py").write_bytes(fake)
    monkeypatch.setattr(grow_patches, "GROWER_SHA256", hashlib.sha256(fake).hexdigest())
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "grow_track_graph", raising=False)
    log = "seed 7 discarded: 0.08 cm2 < --min-size\n[1/9] wrote band-seed12\nseed 9 discarded: x\n"
    (tmp_path / "grow.log").write_text(log)
    grow_patches.villa_grower(tmp_path)
    grower = sys.modules.pop("grow_track_graph")
    assert grower.previously_used_seed_rows("patches", "tracks") == {1, 7, 9}


def test_every_patch_names_its_scan(tmp_path):
    """Without it clean_mesh.py cannot know the voxels, and refuses the patches of the guide."""
    for name, more in (("a", {}), ("b", {"volume": "20260101000000"})):
        (tmp_path / name).mkdir()
        about = json.dumps({"uuid": name, "area_cm2": 0.5} | more)
        (tmp_path / name / "meta.json").write_text(about)
    source = "https://x.org/PHerc0139/20250728140407/tracks/PHerc0139_L0.dbm"
    assert grow_patches.areas(tmp_path, source) == [0.5, 0.5]
    read = lambda n: json.loads((tmp_path / n / "meta.json").read_text())
    assert read("a")["volume"] == "20250728140407"
    assert read("b")["volume"] == "20260101000000"
