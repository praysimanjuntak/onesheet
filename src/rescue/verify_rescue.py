"""Offline end-to-end checks on the released crops, alignment tables and test sets."""

import csv
import json
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from core_data import read_png
from pack import write_json
from rescue_data import (
    CACHE,
    PLAN,
    PROTOCOL,
    TRAIN,
    classify,
    disagreements,
    legal_tiles,
)
from rescue_reference import REF
from rescue_targets import ARMS, TARGETS, project, unique_voxels
from rescue_test_data import TEST
from rescue_v4 import ARMS as V4_ARMS
from rescue_v4 import V4
from score import DATA, OUT
from sources import SRC, digest, mesh
from verify_depth import by_group


def chips(sid, meta, rows):
    root = CACHE / sid
    for name, sha in meta["mesh_sha256"].items():
        assert digest(root / name) == sha
    grid = mesh(root)
    allowed = set(legal_tiles(grid))
    png = TRAIN / (sid + ".png")
    assert digest(png) == meta["mask_sha256"]
    canvas = read_png(png)
    assert list(canvas.shape) == meta["maps"]["reader"]["shape"]
    n = meta["selected"]
    counts = np.zeros(3, "i8")
    for suffix, key, part in [
        ("", "chips_sha256", rows[:n]),
        ("-extra", "extra_sha256", rows[n:]),
    ]:
        path = TRAIN / (sid + suffix + ".npz")
        assert digest(path) == meta[key]
        with np.load(path) as f:
            ct, origins = f["ct"], f["origin_yx"]
            assert ct.shape == (len(part), 17, 128, 128) and ct.dtype == np.uint8
            single, dual = classify(f["fine"], f["micro"])
            missing = ~ct.any(1)
            dual[missing] = single[missing] = 0
            np.testing.assert_array_equal(dual, f["target"])
            scores, votes = f["scores"], f["conflicts"]
            assert scores.shape == (len(part), 3, 128, 128)
            if not suffix:
                matched = (single, dual)
        for i, (r, (y, x)) in enumerate(zip(part, origins, strict=True)):
            assert (y, x) == (int(r["row"]), int(r["col"])) and int(r["z1"]) <= PLAN[
                "z_stop"
            ]
            allowed.remove((y, x))
            patch = canvas[y : y + 128, x : x + 128]
            np.testing.assert_array_equal(patch, dual[i])
            np.testing.assert_array_equal(votes[i], disagreements(patch, scores[i]))
            count = np.bincount(patch.ravel(), minlength=3)
            assert tuple(count[1:]) == (int(r["blank"]), int(r["ink"]))
            assert ((votes[i] >= 2).sum(), (votes[i] == 3).sum()) == (
                int(r["two_or_more"]),
                int(r["all_three"]),
            )
            counts += count
    assert np.count_nonzero(canvas) == counts[1:].sum() == meta["ink"] + meta["blank"]
    return grid, np.array([[int(r["row"]), int(r["col"])] for r in rows[:n]]), matched


def sparse(segments):
    archive = DATA / "dist/onesheet-0814.zip"
    old = json.loads((OUT / "native-packs.json").read_text())["0814"]
    assert digest(archive) == old["sha256"]
    with (
        ZipFile(archive) as z,
        z.open("onesheet-0814/surface.npz") as f,
        np.load(f) as d,
    ):
        anchors = d["points_zyx"]
    assert len(anchors) == old["surface"]
    tree, voxels = cKDTree(anchors), cKDTree(np.rint(anchors))
    result = {}
    consumer = json.loads((OUT / "rescue-consumer.json").read_text())
    with np.load(TARGETS / "alignment.npz") as d:
        groups = d["group"].tolist()
        for arm in ARMS:
            path = TARGETS / (arm + ".parquet")
            assert digest(path) == consumer[arm]["sha256"]
            t = pq.read_table(path)
            assert set(t["scroll"].to_pylist()) == {"PHerc0814"} and not any(
                t["grown"].to_pylist()
            )
            assert groups == t["scribble_id"].to_pylist()
            offsets, pos = by_group(t, "points_zyx")
            np.testing.assert_array_equal(offsets, d["offsets"])
            assert unique_voxels(pos).all() and (pos[:, 0] < PLAN["z_stop"]).all()
            rc, normal = d[arm + "_yx"], d[arm + "_normal_zyx"]
            for j, (group, label) in enumerate(
                zip(groups, t["label"].to_pylist(), strict=True)
            ):
                sid, k, key = group.split(":")
                assert key == label and label in ("ink", "no_ink")
                sl = slice(*offsets[j : j + 2])
                k = int(k)
                grid, origins, masks = segments[sid]
                points, n, valid = project(grid, rc[sl] + origins[k])
                assert valid.all()
                np.testing.assert_allclose(points, pos[sl], atol=1e-5, rtol=0)
                np.testing.assert_allclose(n, normal[sl], atol=1e-6, rtol=0)
                labels = masks[arm != "fine"][k][tuple(rc[sl].T)]
                assert (labels == 1 + (key == "ink")).all()
            dist = tree.query(pos, distance_upper_bound=4)[0]
            same = voxels.query(np.rint(pos), distance_upper_bound=0.1)[0]
            result[arm] = {
                "points": len(pos),
                "old_0814_anchors": len(anchors),
                "same_rounded_voxel": int(np.isfinite(same).sum()),
                "within_3.5_voxels": int((dist <= 3.5).sum()),
                "beyond_3.5_voxels": int((dist > 3.5).sum()),
            }
    return result


def verify_v4():
    for arm in V4_ARMS:
        folder = V4 / arm
        with (folder / "canvases.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [r["name"] for r in rows] == PLAN["segments"]
        for row in rows:
            sid = row["sid"]
            path = folder / (sid + ".png")
            assert digest(path) == row["sha256"]
            canvas = read_png(path)
            assert list(canvas.shape) == list(map(int, row["canvas"].split("x")[1:]))
            counts = np.zeros(3, dtype="i8")
            for suffix in (".npz", "-extra.npz"):
                name = sid + suffix
                with np.load(V4 / name) as masks, np.load(TRAIN / name) as chips:
                    origins = chips["origin_yx"]
                    np.testing.assert_array_equal(masks["origin_yx"], origins)
                    label = masks[arm]
                    if arm == "opposing_fine":
                        other = masks["uncertain"]
                        for code in (1, 2):
                            np.testing.assert_array_equal(
                                (label == code).sum((1, 2)), (other == code).sum((1, 2))
                            )
                    v4 = chips["scores"][:, 2]
                    assert not np.any((label > 0) & ((label == 2) != (v4 >= 128)))
                    for patch, (r, c) in zip(label, origins, strict=True):
                        np.testing.assert_array_equal(
                            patch, canvas[r : r + 128, c : c + 128]
                        )
                        counts += np.bincount(patch.ravel(), minlength=3)
            assert tuple(counts[1:]) == (int(row["no_ink"]), int(row["ink"]))
            assert np.count_nonzero(canvas) == counts[1] + counts[2]


def main():
    manifest = json.loads((OUT / "rescue-manifest.json").read_text())
    assert manifest["protocol_sha256"] == digest(PROTOCOL)
    assert manifest["source_manifest_sha256"] == digest(SRC / "manifest.csv")
    with (SRC / "manifest.csv").open() as f:
        previous = {r["segment"][:14] for r in csv.DictReader(f)}
    with (OUT / "rescue-chips.csv").open() as f:
        records = list(csv.DictReader(f))
    assert list(manifest["segments"]) == [s[:14] for s in PLAN["segments"]]
    assert {r["sid"] for r in records} == set(manifest["segments"])
    verify_v4()
    segments = {}
    for sid, m in manifest["segments"].items():
        assert (
            sid not in previous
            and m["scroll"] == PLAN["object"]
            and m["segment"] in PLAN["segments"]
        )
        rows = [r for r in records if r["sid"] == sid]
        assert len(rows) == m["eligible_tiles"]
        segments[sid] = chips(sid, m, rows)
    overlap = sparse(segments)
    specs = json.loads((TEST / "sources.json").read_text())
    assert [s["scroll"] for s in specs] == ["0009B", "0841", "0841", "0841"]
    test_total = 0
    for spec in specs:
        sid = spec["sid"]
        path = TEST / (sid + ".npz")
        assert sid not in segments and digest(path) == spec["sha256"]
        assert f"/PHerc{spec['scroll']}/segments/{spec['segment']}/" in spec["source"]
        with np.load(path) as f:
            y, pos = f["label"], f["origin_yx"]
            assert len(np.unique(pos, axis=0)) == len(y) == spec["n"]
            assert (
                np.count_nonzero(y) == spec["support"] and (y == 2).sum() == spec["ink"]
            )
            assert f["ct"].shape == (len(y), 17, 128, 128)
            test_total += spec["support"]
    for s in json.loads((REF / "sources.json").read_text()):
        assert "/PHerc0139/" in s["labels"] and s["segment"][:14] not in segments
    result = {
        "train_chips": len(records),
        "supervised": sum(int(r["ink"]) + int(r["blank"]) for r in records),
        "test_supervised": test_total,
        "v07_proximity": overlap,
    }
    write_json(OUT / "rescue-checks.json", result)
    print(result)


if __name__ == "__main__":
    main()
