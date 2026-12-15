"""Validate a standalone release against its provenance, pair table and STOS coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from sources import EXCLUDE, TRAIN, digest, volume


def verify(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(folder / name) != expected:
            raise ValueError(f"bad checksum: {name}")
    metadata = json.loads((folder / "provenance.json").read_text())
    rows = metadata["sites"]
    assert set(metadata["volume"]) == set(TRAIN)
    assert len({r["site"] for r in rows}) == len(rows)
    assert all(r["scroll"] in TRAIN and EXCLUDE not in r["segments"] for r in rows)
    for obj in TRAIN:
        zz = {
            part: [
                r["index"][0] for r in rows if r["scroll"] == obj and r["split"] == part
            ]
            for part in ("train", "test")
        }
        assert min(zz["test"]) - max(zz["train"]) >= 2, obj
    for part in ("train", "test"):
        specs = json.loads((folder / (part + ".json")).read_text())
        assert {spec["volume"] for spec in specs} == {volume(obj) for obj in TRAIN}
        for spec in specs:
            obj = spec["name"].removeprefix("PHerc")
            assert spec["resolution"] == 0 and spec["volume"] == volume(obj)
            filt = [("scroll", "=", spec["name"])]
            table = pq.read_table(folder / spec["labels"], filters=filt)
            pairs = pq.read_table(folder / part / "pairs.parquet", filters=filt)
            groups = table["points_zyx"].combine_chunks()
            pts = groups.values.values.to_numpy().reshape(-1, 3)
            offsets = groups.offsets.to_numpy()
            assert np.isfinite(pts).all() and (np.diff(offsets) > 0).all()
            labels = table["label"].to_pylist()
            assert set(labels) == {"ink", "no_ink"}
            ids = {key: i for i, key in enumerate(table["scribble_id"].to_pylist())}
            assert len(ids) == len(labels)
            indexes = np.array(pairs["site"].to_pylist())
            expected = (pairs["votes"].to_numpy() >= 7) & (
                pairs["separation_vx"].to_numpy() <= 16
            )
            np.testing.assert_array_equal(pairs["stable"].to_numpy(), expected)
            verified = 0
            for r in rows:
                if (r["scroll"], r["split"]) != (obj, part):
                    continue
                key = r["site"]
                assert key == obj + "_" + "_".join(map(str, r["index"]))
                origin = np.array(r["index"], "f4") * 128
                with np.load(folder / part / "samples" / (key + ".npz")) as f:
                    y, xyz, seg, ij = f["y"], f["xyz"], f["segment"], f["pairs"]
                assert len(y) == r["supported"] and y.sum() == r["ink"]
                assert np.all((xyz >= 0) & (xyz < 128))
                assert len(np.unique(np.rint(xyz), axis=0)) == len(xyz)
                assert len(ij) == sum(r["classes"])
                assert (seg[ij[:, 0]] != seg[ij[:, 1]]).all()
                assert np.array_equal(
                    np.bincount(y[ij].sum(1).astype(int), minlength=3), r["classes"]
                )
                indices = np.flatnonzero(indexes == key)
                assert len(indices) == len(ij)
                verified += len(indices)
                for side, subset in zip("ab", ij.T, strict=True):
                    assert np.array_equal(
                        pairs[side + "_id"].to_numpy()[indices], subset
                    )
                    assert np.array_equal(
                        pairs[side + "_ink"].to_numpy()[indices], y[subset]
                    )
                    for j, k in enumerate("zyx"):
                        np.testing.assert_array_equal(
                            pairs[side + "_" + k].to_numpy()[indices],
                            xyz[subset, 2 - j] + origin[j],
                        )
                for i, sid in enumerate(r["segments"]):
                    for state, label in enumerate(("no_ink", "ink")):
                        mask = (seg == i) & (y == state)
                        if not mask.any():
                            continue
                        row = ids.pop(f"{key}:{sid}:{label}")
                        assert labels[row] == label
                        np.testing.assert_array_equal(
                            pts[offsets[row] : offsets[row + 1]],
                            xyz[mask, ::-1] + origin,
                        )
            assert not ids and verified == len(pairs)
            print(part, obj, len(pts), "anchors,", verified, "pairs OK")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=Path("data/release"))
    verify(cli.parse_args().folder)
