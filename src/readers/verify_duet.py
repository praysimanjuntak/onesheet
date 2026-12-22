"""Offline consumer verification: physical pairing, reference indexing, scores and controls."""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from duet import PACK, SCROLLS, endpoints
from duet_score import columns, evaluate
from sources import digest


def verify(obj, surfaces, expected):
    table = pq.read_table(PACK / f"{obj}.parquet")
    xyz = endpoints(table)
    with np.load(PACK / f"{obj}-queries.npz") as q:
        zyx, normals = q["zyx"], q["normal_zyx"]
    np.testing.assert_array_equal(zyx, xyz[:, :, ::-1])
    assert np.isfinite(xyz).all() and (xyz > 0).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1, atol=1e-5)
    for i, axis in enumerate("zyx"):
        np.testing.assert_array_equal(normals[:, :, i], columns(table, "n" + axis))
    delta = zyx[:, 1] - zyx[:, 0]
    distance = np.linalg.norm(delta, axis=1)
    np.testing.assert_allclose(table["distance"].to_numpy(), distance, atol=1e-4)
    assert (distance >= 12 - 1e-4).all() and (distance <= 56 + 1e-4).all()
    assert ((normals[:, 0] * normals[:, 1]).sum(1) >= 0.9 - 1e-5).all()
    assert (
        abs((normals * delta[:, None]).sum(2)) >= 0.92 * distance[:, None] - 1e-4
    ).all()
    assert table["gap_votes"].to_numpy().max() <= 5
    for key, width in (("block", 256), ("review_cell", 128)):
        _, block = np.unique(
            xyz.mean(1).astype(int) // width, axis=0, return_inverse=True
        )
        np.testing.assert_array_equal(table[key].to_numpy(), block)
    ids = columns(table, "segment")
    assert (ids[:, 0] != ids[:, 1]).all()
    uv = np.stack([columns(table, name) for name in ("row", "col")], axis=2)
    for sid in np.unique(ids):
        row = surfaces[sid]
        pos = uv[ids == sid] - row["origin"]
        assert obj == row["scroll"] and (pos >= 0).all() and (pos < row["shape"]).all()
        assert (pos % 2 == 0).all() and len(pos) == len(np.unique(pos, axis=0))
    ink = columns(table, "ink")
    assert (
        np.isin(ink, [0, 1]).all() and not (columns(table, "narrow") & (ink == 0)).any()
    )
    with np.load(PACK / f"{obj}-scores.npz") as f:
        for name in f.files:
            if name == "competing":
                continue
            scores = f[name]
            assert (scores >= 0).all() and (scores <= 1).all()
            uses = [(name, None)]
            if name in ("reader", "argus"):
                uses.append((name + "-reject", ~f["competing"]))
            for key, mask in uses:
                for row in evaluate(table, scores, mask):
                    target = expected.pop((obj, key, row["target"], row["stratum"]))
                    for k, v in row.items():
                        if v is None or isinstance(v, str):
                            assert target[k] == (v or ""), (obj, key, k)
                        else:
                            assert np.isclose(
                                float(target[k]), v, rtol=1e-7, atol=1e-9
                            ), (obj, key, k)
    print(
        obj,
        len(table),
        "unique endpoint pairs; blank/mixed/both",
        np.bincount(ink.sum(1).astype(int)),
    )


def main():
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if digest(PACK / name) != sha:
            raise ValueError(f"dataset digest mismatch: {name}")
    with Path("results/duet.csv").open() as f:
        expected = {
            (r["scroll"], r["model"], float(r["target"]), r["stratum"]): r
            for r in csv.DictReader(f)
        }
    surfaces = json.loads((PACK / "surfaces.json").read_text())
    for obj in SCROLLS:
        verify(obj, surfaces, expected)
    assert not expected, "missing result rows"
    print("All published operating points reproduced without CT or GPU.")


if __name__ == "__main__":
    main()
