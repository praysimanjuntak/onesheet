"""Check OneSheet Core and its relationships without any CT or model download."""

import csv
import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from core_data import PACK, STEP, read_png
from pack import PACK as INPUT
from sources import EXCLUDE, TRAIN, digest, volume


def verify_links():
    links = defaultdict(list)
    with (PACK / "overlap.csv").open() as f:
        for r in csv.DictReader(f):
            for side in ("a", "b"):
                links[r[side]].append((r, side))
    with (PACK / "core.csv").open() as f:
        records = list(csv.DictReader(f))
    with (PACK / "canvases.csv").open() as f:
        canvases = {r["sid"]: r for r in csv.DictReader(f)}
    seen = set()
    for r in records:
        sid = r["sid"]
        labels = read_png(PACK / f"{sid}.png")
        flags = read_png(PACK / f"{sid}-views.png")
        assert (
            sid != EXCLUDE
            and tuple(map(int, canvases[sid]["canvas"].split("x")[1:])) == labels.shape
        )
        assert labels.shape == tuple(n * STEP for n in flags.shape)
        assert digest(PACK / f"{sid}.png") == r["sha256"] == canvases[sid]["sha256"]
        assert digest(PACK / f"{sid}-views.png") == r["views_sha256"]
        observed = np.bincount(labels.ravel(), minlength=3)
        assert observed[1:].tolist() == [int(r["background"]), int(r["ink"])]
        expected = np.zeros_like(flags)
        for pair, side in links[sid]:
            key = pair["a"] + "-" + pair["b"]
            with np.load(PACK / f"{key}.npz") as f:
                rc = f[side].astype(int)
                a, b = f["class_a"], f["class_b"]
                assert np.isin(a, [1, 2]).all() and np.isin(b, [1, 2]).all()
                assert len(rc) == int(pair["n"]) and np.count_nonzero(a != b) == int(
                    pair["discordant"]
                )
                assert np.all((rc >= 0) & (rc < labels.shape)) and np.all(
                    rc % STEP == 1
                )
                assert np.isfinite(f["gap"]).all() and (f["gap"] <= 3.5).all()
                status = np.where(a == b, 1, 2).astype("u1")
                np.bitwise_or.at(expected, tuple((rc // STEP).T), status)
                seen.add(key)
        np.testing.assert_array_equal(expected, flags)
        y, x = np.nonzero(flags >= 2)
        blocks = labels.reshape(len(flags), STEP, flags.shape[1], STEP)
        assert not blocks[y, :, x, :].any(), sid
    print("verified", len(records), "mask pairs and", len(seen), "cross-render tables")


def verify_points():
    """All released 3D targets must also exist in the same original training group."""
    specs = json.loads((PACK / "train.json").read_text())
    assert {s["volume"] for s in specs} == {volume(obj) for obj in TRAIN}
    assert all(s["labels"] == "stos.parquet" and s["resolution"] == 0 for s in specs)
    active = pq.read_table(PACK / "stos.parquet")
    original = pq.read_table(INPUT / "train/stos.parquet")

    def groups(table):
        points = table["points_zyx"].combine_chunks()
        offset = points.offsets.to_numpy()
        xyz = points.values.values.to_numpy().reshape(-1, 3)
        assert np.isfinite(xyz).all() and np.all(np.diff(offset) > 0)
        ids = table["scribble_id"].to_pylist()
        assert len(set(ids)) == len(ids)
        return {k: xyz[offset[i] : offset[i + 1]] for i, k in enumerate(ids)}

    old, new = groups(original), groups(active)
    total = 0
    for k, p in new.items():
        a = np.ascontiguousarray(old[k]).view("V12").ravel()
        b = np.ascontiguousarray(p).view("V12").ravel()
        assert np.isin(b, a).all(), k
        total += len(p)
    pairs = pq.read_table(PACK / "pairs.parquet")
    actual = defaultdict(list)
    for r in pairs.to_pylist():
        for side in "ab":
            prefix = side + "_"
            label = "ink" if r[prefix + "ink"] else "no_ink"
            key = f"{r['site']}:{r[prefix + 'segment']}:{label}"
            actual[key].append([r[prefix + k] for k in "zyx"])
    for k, items in actual.items():
        assert np.isin(
            np.array(items, "f4").view("V12"), np.ascontiguousarray(new[k]).view("V12")
        ).all(), k
    print(
        "verified",
        total,
        "original training points,",
        len(pairs),
        "both-endpoint pairs",
    )


if __name__ == "__main__":
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if digest(PACK / name) != sha:
            raise ValueError(name)
    verify_links()
    verify_points()
