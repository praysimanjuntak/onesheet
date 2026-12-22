"""Verify the released training supports, optionally using a local Flywheel install."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from depth_data import PROFILES, SOFT, TARGETS, blocks, load_profiles
from depth_rays import sample_path
from pack import write_json
from score import OUT
from sources import EXCLUDE, SCANS, TRAIN, digest, volume

FLY = "2f29a5aef5c02f7e8a62461e997ad97f1f950d03"
MODULES = {
    "src/vesuvius_flywheel/compliance/firewall.py": "227c9e948e6b4bc58f027ccaaea9f631108ee4d9f433be1115023668a21f733a",
    "src/vesuvius_flywheel/ink3d/parquet_targets.py": "c85fec7d56d36ee4e8fddfac61ded60757f57a9d3128621deef2070253964537",
    "data/catalog/grand_prize_2027_registry.json": "9f5c5020759d9ee75547fe812d1a2be9fff82c2a3bf34ab4744030be34b98c07",
}


def loader(path):
    from vesuvius_flywheel.compliance import firewall
    from vesuvius_flywheel.ink3d import parquet_targets

    checkout = Path(firewall.__file__).resolve().parents[3]
    for p, h in MODULES.items():
        if digest(checkout / p) != h:
            raise ValueError(f"Use Flywheel {FLY}: changed {p}")
    if not Path(parquet_targets.__file__).samefile(
        checkout / "src/vesuvius_flywheel/ink3d/parquet_targets.py"
    ):
        raise ValueError("mixed Flywheel installs")
    return parquet_targets.StosParquetIndex(
        path, firewall=firewall.ComplianceFirewall()
    )


def check_cube(index, row, origin, v, y):
    out = index.rasterize_bbox(
        scroll=row["scroll"],
        volume_id=row["volume_id"],
        bbox_zyx=(*origin, *(origin + 128)),
        pyramid_level=0,
        include_grown=False,
        dilate_radius=0,
        purpose="train",
    )
    assert out["n_pos_pts"] == int(y.sum()) and out["n_neg_pts"] == len(y) - int(
        y.sum()
    )
    assert np.count_nonzero(out["ink_mask"]) == len(y)
    assert np.count_nonzero(out["ink_target"]) == int(y.sum())
    assert (out["ink_mask"][tuple(v.T)] == 1).all()
    np.testing.assert_array_equal(out["ink_target"][tuple(v.T)], y)


def by_group(t, k):
    result = t[k].combine_chunks()
    data = result.values
    return result.offsets.to_numpy(), (
        data.values.to_numpy().reshape(-1, 3) if k.endswith("_zyx") else data.to_numpy()
    )


def verify_arm(arm, train, rows, cubes, use_flywheel):
    path = TARGETS / (arm + ".parquet")
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest == [
        {
            "name": "PHerc" + obj,
            "volume": volume(obj),
            "labels": path.name,
            "resolution": 0,
        }
        for obj in TRAIN
    ]
    index = loader(path) if use_flywheel else None
    t = pq.read_table(path)
    assert set(t["source"].to_pylist()) == {"reader-v2-pseudo"} and set(
        t["grown"].to_pylist()
    ) == {False}
    names = t["scribble_id"].to_pylist()
    groups = {k: j for j, k in enumerate(names)}
    assert len(t) == len(groups)
    offs, points = by_group(t, "points_zyx")
    assert np.all(np.diff(offs) > 0) and np.isfinite(points).all()
    if arm == "soft":
        assert t.drop(["grown"]).equals(pq.read_table(SOFT / "stos.parquet"))
    else:
        align = pq.read_table(TARGETS / "alignment.parquet")
        assert names == align["scribble_id"].to_pylist()
        meta = {}
        for k in ("normals_zyx", "point_id", "quarters"):
            bounds, meta[k] = by_group(align, k)
            np.testing.assert_array_equal(bounds, offs)
    result = defaultdict(Counter)
    for name, sl, d2 in blocks(train):
        r = rows[name]
        row = cubes[name]
        obj = r["scroll"]
        assert row["volume_id"] == SCANS[obj][:14] and row["scroll"] == "PHerc" + obj
        assert (
            row["ct_sha256"] == r["ct_sha256"] and float(row["delta_voxels"]) == d2 / 2
        )
        origin = np.asarray(r["index"], "i4") * 128
        for zyx, j in zip("zyx", origin, strict=True):
            assert int(row[zyx + "0"]) == j and int(row[zyx + "1"]) == j + 128
        with np.load(sample_path(r)) as f:
            a = f["xyz"][:, ::-1]
            n = f["normal"][:, ::-1]
            y = f["y"]
            seg = f["segment"]
        np.testing.assert_array_equal(train["ink"][sl], y)
        np.testing.assert_array_equal(train["segment"][sl], seg)
        sel = "sampled" if arm == "soft" else "matched"
        ok = train[sel][sl]
        assert int(row[sel]) == int(ok.sum()) and int(row[sel + "_ink"]) == int(
            y[ok].sum()
        )
        v = np.empty((len(y), 3), "i4")
        for i, sid in enumerate(r["segments"]):
            assert sid != EXCLUDE
            for k, label in enumerate(("no_ink", "ink")):
                ids = np.flatnonzero(ok & (seg == i) & (y == k))
                if not len(ids):
                    continue
                g = groups.pop(f"{name}:{sid}:{label}")
                assert (
                    t["scroll"][g].as_py() == row["scroll"]
                    and t["label"][g].as_py() == label
                )
                take = slice(*offs[g : g + 2])
                p = points[take]
                if arm != "soft":
                    np.testing.assert_array_equal(meta["point_id"][take], ids)
                    np.testing.assert_array_equal(
                        meta["quarters"][take], train["quarters"][sl][ids]
                    )
                    np.testing.assert_array_equal(meta["normals_zyx"][take], n[ids])
                expected = a[ids] + (0.5 * d2 * n[ids] if arm == "depth" else 0)
                np.testing.assert_array_equal(p, expected + origin.astype("f4"))
                v[ids] = np.rint(p).astype("i4") - origin
        voxels = v[ok]
        labels = y[ok]
        flat = np.ravel_multi_index(voxels.T, (128,) * 3)
        assert len(np.unique(flat)) == len(labels)
        if index is not None:
            check_cube(index, row, origin, voxels, labels)
        moved = np.any(
            voxels != np.rint(a[ok] + origin.astype("f4")).astype("i4") - origin, axis=1
        )
        assert int(moved.sum()) == (int(row["moved_voxels"]) if arm == "depth" else 0)
        result[obj].update(
            blocks=1, points=len(labels), ink=int(labels.sum()), moved=int(moved.sum())
        )
    assert not groups
    return {
        "objects": dict(result),
        "all": sum(result.values(), Counter()),
        "sha256": digest(path),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--flywheel",
        action="store_true",
        help="Use the pinned Flywheel checkout on PYTHONPATH",
    )
    args = p.parse_args()
    rows = json.loads((PROFILES / "sites.json").read_text())
    for obj in TRAIN:
        train_z, test_z = (
            [r["index"][0] for r in rows if r["scroll"] == obj and r["split"] == part]
            for part in ("train", "test")
        )
        assert max(train_z) + 2 <= min(test_z)
    records = {r["site"]: r for r in rows if r["split"] == "train"}
    with (TARGETS / "cubes.csv").open() as file:
        cubes = {r["site"]: r for r in csv.DictReader(file)}
    train = load_profiles("train")
    assert len(cubes) == len(records) == len(train["site"]) and set(
        train["site"]
    ) == set(records) == set(cubes)
    assert not np.any(train["matched"] & ~train["sampled"])
    results = {}
    for arm in ("soft", "entry", "depth"):
        results[arm] = verify_arm(arm, train, records, cubes, args.flywheel)
        print(arm, results[arm]["all"], flush=True)
    if args.flywheel:
        write_json(
            OUT / "depth-consumer.json",
            {"flywheel": FLY, "files": MODULES, "arms": results},
        )


if __name__ == "__main__":
    main()
